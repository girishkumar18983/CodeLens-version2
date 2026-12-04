"""Static API route, schema, and dependency discovery for common frameworks."""
import ast
import os
import re
from pathlib import Path

from ingestion.file_filter import IGNORED_DIRECTORIES, get_language, should_ignore


MAX_SOURCE_FILES = 20_000
MAX_FILE_BYTES = 2_000_000
MAX_TOTAL_BYTES = 500_000_000
HTTP_METHODS = {"get", "post", "put", "patch", "delete", "options", "head", "trace"}
AUTH_HINTS = ("auth", "token", "oauth", "bearer", "api_key", "apikey", "current_user",
              "principal", "identity", "security", "login_required")


def _name(node):
    try:
        return ast.unparse(node)
    except Exception:
        return "unknown"


def _call_name(node):
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _constant(node, default=None):
    try:
        return ast.literal_eval(node)
    except Exception:
        return default


def _calls(node):
    return [item for item in ast.walk(node) if isinstance(item, ast.Call)]


def _model_classes(tree, file_path):
    models = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        bases = {_call_name(base) or _name(base).split(".")[-1] for base in node.bases}
        if not bases.intersection({"BaseModel", "RootModel"}) and not any(base.endswith("BaseModel") for base in bases):
            continue
        fields = []
        for member in node.body:
            if isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name):
                default = _name(member.value) if member.value is not None else None
                description = None
                if isinstance(member.value, ast.Call) and _call_name(member.value) == "Field":
                    description_kw = next((kw.value for kw in member.value.keywords if kw.arg == "description"), None)
                    description = _constant(description_kw)
                    if member.value.args:
                        default = _name(member.value.args[0])
                    else:
                        default_kw = next((kw.value for kw in member.value.keywords if kw.arg == "default"), None)
                        factory_kw = next((kw.value for kw in member.value.keywords if kw.arg == "default_factory"), None)
                        default = _name(default_kw) if default_kw is not None else (f"factory: {_name(factory_kw)}" if factory_kw is not None else "...")
                required = default is None or default == "..."
                fields.append({"name": member.target.id, "type": _name(member.annotation),
                               "required": required, "default": None if required else default,
                               "description": description})
        models.append({"name": node.name, "file_path": file_path, "line": node.lineno,
                       "fields": fields, "kind": "Pydantic model"})
    return models


def _model_name(annotation):
    if annotation is None:
        return None
    if isinstance(annotation, ast.Subscript):
        if isinstance(annotation.value, ast.Name) and annotation.value.id == "Annotated":
            first = annotation.slice.elts[0] if isinstance(annotation.slice, ast.Tuple) else annotation.slice
            return _model_name(first)
        return _model_name(annotation.value)
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        return _model_name(annotation.left) or _model_name(annotation.right)
    if isinstance(annotation, ast.Name):
        return annotation.id
    if isinstance(annotation, ast.Attribute):
        return annotation.attr
    return None


def _model_refs(node, model_names):
    if node is None:
        return []
    found = []
    for item in ast.walk(node):
        if isinstance(item, (ast.Name, ast.Attribute)):
            name = item.id if isinstance(item, ast.Name) else item.attr
            if name in model_names and name not in found:
                found.append(name)
    return found


def _literal_path(call):
    if call.args:
        value = _constant(call.args[0])
        if isinstance(value, str):
            return value
    for keyword in call.keywords:
        if keyword.arg in {"path", "rule"}:
            value = _constant(keyword.value)
            if isinstance(value, str):
                return value
    return None


def _marker_default(call):
    if call is None:
        return None
    if call.args:
        return call.args[0]
    return next((keyword.value for keyword in call.keywords if keyword.arg == "default"), None)


def _dependency_names(expressions):
    names, auth = [], False
    for expression in expressions:
        for call in _calls(expression):
            if _call_name(call) not in {"Depends", "Security"}:
                continue
            dependency = (_call_name(call.args[0]) or "dependency") if call.args else "dependency"
            if dependency and dependency not in names:
                names.append(dependency)
            if _call_name(call) == "Security" or any(hint in dependency.lower() for hint in AUTH_HINTS):
                auth = True
    return names, auth


def _fastapi_file(tree, file_path, model_names, auth_schemes):
    routes, prefixes = [], {}
    imports = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imports[alias.asname or alias.name] = node.module or ""
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imports[alias.asname or alias.name.split(".")[0]] = alias.name
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = node.value
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if isinstance(value, ast.Call) and _call_name(value) == "APIRouter":
                prefix_kw = next((kw.value for kw in value.keywords if kw.arg == "prefix"), None)
                router_dependencies = next((kw.value for kw in value.keywords if kw.arg == "dependencies"), None)
                router_deps, router_auth = _dependency_names([router_dependencies] if router_dependencies else [])
                for target in targets:
                    if isinstance(target, ast.Name):
                        prefixes[target.id] = (_constant(prefix_kw, "") or "", router_deps, router_auth)
            if isinstance(value, ast.Call) and _call_name(value) in {"HTTPBearer", "OAuth2PasswordBearer", "OAuth2AuthorizationCodeBearer", "APIKeyHeader", "APIKeyCookie", "HTTPBasic"}:
                for target in targets:
                    if isinstance(target, ast.Name):
                        auth_schemes.add(target.id)

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call) or not isinstance(decorator.func, ast.Attribute):
                continue
            attr = decorator.func.attr.lower()
            owner = _call_name(decorator.func.value)
            if attr not in HTTP_METHODS | {"api_route", "websocket"}:
                continue
            route_path = _literal_path(decorator)
            if route_path is None:
                continue
            methods_kw = next((kw.value for kw in decorator.keywords if kw.arg == "methods"), None)
            methods = _constant(methods_kw, None)
            if attr == "websocket":
                methods = ["WEBSOCKET"]
            elif attr == "api_route" and isinstance(methods, (list, tuple)):
                methods = [str(method).upper() for method in methods]
            elif attr == "api_route" and isinstance(methods, str):
                methods = [methods.upper()]
            elif attr == "api_route":
                methods = ["GET"]
            else:
                methods = [attr.upper()]
            prefix, router_deps, router_auth = prefixes.get(owner, ("", [], False))
            path = (prefix.rstrip("/") + "/" + route_path.lstrip("/")) if prefix else route_path
            path_params = set(re.findall(r"\{([^}:]+)(?::[^}]+)?\}", path))
            params, dependencies = [], list(router_deps)
            request_schemas = []
            defaults = list(node.args.defaults)
            default_by_arg = dict(zip([arg.arg for arg in node.args.args[-len(defaults):]] if defaults else [], defaults))
            all_args = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
            kw_defaults = dict(zip([arg.arg for arg in node.args.kwonlyargs], node.args.kw_defaults))
            auth_required = router_auth
            for argument in all_args:
                if argument.arg in {"self", "cls", "request", "websocket", "response", "background_tasks"}:
                    continue
                annotation = argument.annotation
                annotation_type = _model_name(annotation)
                annotation_models = _model_refs(annotation, model_names)
                default_node = default_by_arg.get(argument.arg, kw_defaults.get(argument.arg))
                markers = [call for call in _calls(annotation) if _call_name(call) in {"Path", "Query", "Header", "Cookie", "Body", "Form", "File", "Depends", "Security"}]
                if isinstance(default_node, ast.Call) and _call_name(default_node) in {"Path", "Query", "Header", "Cookie", "Body", "Form", "File", "Depends", "Security"}:
                    markers.append(default_node)
                marker = markers[0] if markers else None
                marker_name = _call_name(marker) if marker else ""
                marker_default = _marker_default(marker)
                required = default_node is None or (marker_default is not None and _name(marker_default) == "...")
                if marker_name in {"Depends", "Security"}:
                    dependency = _call_name(marker.args[0]) if marker.args else "dependency"
                    if dependency not in dependencies:
                        dependencies.append(dependency)
                    if marker_name == "Security" or any(hint in dependency.lower() for hint in AUTH_HINTS) or dependency in auth_schemes:
                        auth_required = True
                    params.append({"name": argument.arg, "type": _name(annotation) if annotation else "Any",
                                   "location": "dependency", "required": False, "default": None})
                    continue
                if marker_name in {"Path", "Query", "Header", "Cookie", "Body", "Form", "File"}:
                    locations = {"Path": "path", "Query": "query", "Header": "header", "Cookie": "cookie",
                                 "Body": "body", "Form": "form", "File": "file"}
                    location = locations[marker_name]
                    if marker_name in {"Path", "Body", "Form", "File"} and marker_default is not None:
                        required = _name(marker_default) == "..."
                elif argument.arg in path_params:
                    location = "path"
                    required = True
                elif annotation_models:
                    location = "body"
                    request_schemas.extend(annotation_models)
                else:
                    location = "query"
                if annotation_type in auth_schemes or any(hint in (annotation_type or "").lower() for hint in AUTH_HINTS):
                    auth_required = True
                params.append({"name": argument.arg, "type": _name(annotation) if annotation else "Any",
                               "location": location, "required": bool(required),
                               "default": None if default_node is None or required else _name(default_node)})
            decorator_kwargs = {kw.arg: kw.value for kw in decorator.keywords if kw.arg}
            response_model_node = decorator_kwargs.get("response_model")
            response_model = _name(response_model_node) if response_model_node is not None else None
            response_annotation = _name(node.returns) if node.returns else None
            response_schemas = _model_refs(response_model_node, model_names) if response_model_node is not None else _model_refs(node.returns, model_names)
            status_code_node = decorator_kwargs.get("status_code")
            status_code = 200 if status_code_node is None else _constant(status_code_node, _name(status_code_node))
            all_deps, deps_auth = _dependency_names([decorator])
            dependencies.extend(item for item in all_deps if item not in dependencies)
            auth_required = auth_required or deps_auth
            routes.extend({
                "framework": "FastAPI", "method": method, "path": path,
                "name": node.name, "file_path": file_path, "line": node.lineno,
                "parameters": params,
                "request_schemas": list(dict.fromkeys(request_schemas)),
                "response_schemas": list(dict.fromkeys(response_schemas)),
                "response_model": response_model or response_annotation,
                "status_code": status_code,
                "authentication_required": bool(auth_required),
                "dependencies": dependencies,
                "dependency_modules": sorted({imports[name] for name in dependencies if name in imports and imports[name]}),
                "_router_name": owner if owner in prefixes else None,
            } for method in methods)
    return routes


def _flask_file(tree, source, file_path):
    routes = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if not isinstance(decorator, ast.Call):
                continue
            attr = _call_name(decorator.func).lower()
            if attr not in HTTP_METHODS | {"route"}:
                continue
            path = _literal_path(decorator)
            if path is None:
                continue
            methods_node = next((kw.value for kw in decorator.keywords if kw.arg == "methods"), None)
            methods = _constant(methods_node, ["GET"])
            if attr != "route":
                methods = [attr.upper()]
            body_source = ast.get_source_segment(source, node) or ""
            params = []
            for location, pattern in (("query", r"request\.args(?:\.get)?\s*\(?\s*[\"']([^\"']+)"),
                                      ("body", r"request\.(?:json|form)(?:\.get)?\s*\(?\s*[\"']([^\"']+)"),
                                      ("header", r"request\.headers(?:\.get)?\s*\(?\s*[\"']([^\"']+)")):
                params.extend({"name": name, "type": "unknown", "location": location, "required": False, "default": None}
                              for name in re.findall(pattern, body_source))
            auth = any(any(hint in _call_name(dec).lower() for hint in AUTH_HINTS) for dec in node.decorator_list)
            response_object = re.search(r"jsonify\s*\(\s*\{([^}]+)", body_source)
            response_keys = sorted(set(re.findall(r"[\"']([A-Za-z_][\w]*)[\"']\s*:", response_object.group(1)))) if response_object else []
            routes.extend({"framework": "Flask", "method": str(method).upper(), "path": path,
                           "name": node.name, "file_path": file_path, "line": node.lineno,
                           "parameters": params, "request_schemas": [], "response_schemas": [],
                           "response_model": "JSON fields: " + ", ".join(response_keys) if response_keys else None,
                           "status_code": 200, "authentication_required": auth,
                           "dependencies": [], "dependency_modules": []} for method in methods)
    return routes


def _express_routes(source, file_path):
    routes = []
    pattern = re.compile(r"\b(?:app|router|server)\.(get|post|put|patch|delete|options|head)\s*\(\s*(['\"`])([^'\"`]+)\2", re.IGNORECASE)
    matches = list(pattern.finditer(source))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else min(len(source), match.end() + 4000)
        body = source[match.start():end]
        path = match.group(3)
        params = []
        for location, expression in (("path", r"req\.params(?:\.|\[\s*['\"])([A-Za-z_][\w]*)"),
                                     ("query", r"req\.query(?:\.|\[\s*['\"])([A-Za-z_][\w]*)"),
                                     ("body", r"req\.body(?:\.|\[\s*['\"])([A-Za-z_][\w]*)")):
            params.extend({"name": name, "type": "unknown", "location": location, "required": location == "path", "default": None}
                          for name in re.findall(expression, body))
        path_params = set(re.findall(r":([A-Za-z_][\w]*)", path))
        for name in path_params:
            if not any(item["name"] == name and item["location"] == "path" for item in params):
                params.append({"name": name, "type": "unknown", "location": "path", "required": True, "default": None})
        middleware = re.findall(r"\b([A-Za-z_]\w*(?:auth|Auth|authenticate|authorize|requireLogin)[A-Za-z_]*)\b",
                                source[match.end():min(len(source), match.end() + 500)])
        routes.append({"framework": "Express", "method": match.group(1).upper(), "path": path,
                       "name": "", "file_path": file_path, "line": source.count("\n", 0, match.start()) + 1,
                       "parameters": params, "request_schemas": [], "response_schemas": [],
                       "response_model": "JSON response" if re.search(r"\.json\s*\(", body) else None,
                       "status_code": None, "authentication_required": bool(middleware),
                       "dependencies": list(dict.fromkeys(middleware)), "dependency_modules": []})
    return routes


def _apply_fastapi_router_mounts(parsed, routes):
    mounts = {}
    for framework, file_path, _, tree in parsed:
        if framework != "FastAPI":
            continue
        aliases = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for item in node.names:
                    aliases[item.asname or item.name] = item.name
            if not isinstance(node, ast.Call) or _call_name(node) != "include_router" or not node.args:
                continue
            router_name = _call_name(node.args[0])
            prefix_node = next((kw.value for kw in node.keywords if kw.arg == "prefix"), None)
            prefix = _constant(prefix_node, "") or ""
            dependencies_node = next((kw.value for kw in node.keywords if kw.arg == "dependencies"), None)
            dependencies, authenticated = _dependency_names([dependencies_node] if dependencies_node else [])
            details = (prefix, tuple(dependencies), authenticated)
            for key in {router_name, aliases.get(router_name, router_name)}:
                mounts.setdefault(key, set()).add(details)
    for route in routes:
        router_name = route.pop("_router_name", None)
        if not router_name or router_name not in mounts or len(mounts[router_name]) != 1:
            continue
        prefix, dependencies, authenticated = next(iter(mounts[router_name]))
        if prefix:
            route["path"] = prefix.rstrip("/") + "/" + route["path"].lstrip("/")
        route["dependencies"] = list(dict.fromkeys(list(dependencies) + route["dependencies"]))
        route["authentication_required"] = route["authentication_required"] or authenticated or any(
            any(hint in dependency.lower() for hint in AUTH_HINTS) for dependency in dependencies
        )


def scan_api_repository(repository_root, *, max_files=MAX_SOURCE_FILES, max_file_bytes=MAX_FILE_BYTES,
                        max_total_bytes=MAX_TOTAL_BYTES):
    root = Path(repository_root).resolve()
    files = []
    skipped = []
    errors = []
    total_bytes = 0
    for base, dirs, names in os.walk(root):
        dirs[:] = sorted(name for name in dirs if name not in IGNORED_DIRECTORIES and not name.startswith("."))
        for name in sorted(names):
            path = Path(base) / name
            relative = path.relative_to(root).as_posix()
            language = get_language(path)
            if language not in {"python", "javascript", "typescript"} or should_ignore(Path(relative)):
                continue
            if len(files) >= max_files:
                skipped.append(relative)
                continue
            try:
                size = path.stat().st_size
                if size > max_file_bytes or size + total_bytes > max_total_bytes:
                    skipped.append(relative)
                    continue
                source = path.read_text(encoding="utf-8")
                total_bytes += size
                files.append((relative, language, source))
            except (OSError, UnicodeError) as exc:
                errors.append({"file_path": relative, "error": str(exc)})

    parsed, models, functions, frameworks = [], [], {}, set()
    auth_schemes = set()
    for file_path, language, source in files:
        if language == "python":
            try:
                tree = ast.parse(source, filename=file_path)
            except SyntaxError as exc:
                errors.append({"file_path": file_path, "error": f"line {exc.lineno}: {exc.msg}"})
                continue
            file_frameworks = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    if module.startswith("fastapi"):
                        file_frameworks.add("FastAPI")
                    if module.startswith("flask"):
                        file_frameworks.add("Flask")
                if isinstance(node, ast.Call):
                    name = _call_name(node)
                    if name == "FastAPI":
                        file_frameworks.add("FastAPI")
                    elif name in {"Flask", "Blueprint"}:
                        file_frameworks.add("Flask")
            models.extend(_model_classes(tree, file_path))
            functions[file_path] = {node.name: node for node in ast.walk(tree)
                                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
            if "FastAPI" in file_frameworks:
                frameworks.add("FastAPI")
                parsed.append(("FastAPI", file_path, source, tree))
            if "Flask" in file_frameworks:
                frameworks.add("Flask")
                parsed.append(("Flask", file_path, source, tree))
        elif language in {"javascript", "typescript"} and re.search(r"\bexpress\s*\(|from\s+['\"]express['\"]|require\(['\"]express['\"]\)", source):
            frameworks.add("Express")
            parsed.append(("Express", file_path, source, None))

    model_map = {model["name"]: model for model in models}
    routes = []
    for framework, file_path, source, tree in parsed:
        if framework == "FastAPI":
            routes.extend(_fastapi_file(tree, file_path, set(model_map), auth_schemes))
        elif framework == "Flask":
            routes.extend(_flask_file(tree, source, file_path))
        else:
            routes.extend(_express_routes(source, file_path))

    _apply_fastapi_router_mounts(parsed, routes)

    for route in routes:
        route["request_models"] = [model_map[name] for name in route.pop("request_schemas", []) if name in model_map]
        route["response_models"] = [model_map[name] for name in route.pop("response_schemas", []) if name in model_map]
        route["dependency_links"] = []
        for dependency in route["dependencies"]:
            matches = [(file_path, node) for file_path, functions_by_name in functions.items()
                       for name, node in functions_by_name.items() if name == dependency]
            for _, dependency_node in matches:
                for call in _calls(dependency_node):
                    call_name = _call_name(call)
                    status_kw = next((kw.value for kw in call.keywords if kw.arg == "status_code"), None)
                    status = _constant(status_kw)
                    if (call_name in auth_schemes or any(hint in call_name.lower() for hint in AUTH_HINTS)
                            or (call_name == "HTTPException" and status in {401, 403})):
                        route["authentication_required"] = True
            route["dependency_links"].extend({"name": dependency, "file_path": file_path, "line": node.lineno}
                                              for file_path, node in matches[:5])
        for model in route["request_models"] + route["response_models"]:
            route["dependency_links"].append({"name": model["name"], "file_path": model["file_path"], "line": model["line"]})
    routes.sort(key=lambda item: (item["path"], item["method"], item["file_path"], item["line"]))
    return {
        "repository": str(root), "frameworks": sorted(frameworks), "routes": routes,
        "models": sorted(models, key=lambda item: (item["file_path"], item["name"])),
        "files_scanned": len(files), "skipped_files": skipped, "parse_errors": errors,
        "route_count": len(routes),
    }
