# backend/knowledge_base.py
"""
Unified API Knowledge Base for TCS BaNCS
Fixed version with proper async method
"""

import json
import yaml
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from difflib import SequenceMatcher
import logging

from .config import settings

logger = logging.getLogger(__name__)


def spec_files() -> List[Tuple[Path, Dict[str, Any]]]:
    """Every OpenAPI/Swagger/Postman file in api_specs/ and collections/, parsed.

    The one file reader: the knowledge base and the MCP server (apiweaver.py) both build from it.
    """
    found = []
    for spec_dir in ("api_specs", "collections"):
        for file_path in sorted(Path(spec_dir).glob("*")):
            if file_path.suffix not in (".json", ".yaml", ".yml"):
                continue
            try:
                with open(file_path) as f:
                    data = json.load(f) if file_path.suffix == ".json" else yaml.safe_load(f)
                if isinstance(data, dict):
                    found.append((file_path, data))
            except Exception as e:
                logger.error(f"Error reading {file_path}: {e}")
    return found


class UnifiedAPIKnowledgeBase:
    """
    The BaNCS endpoints, loaded from the API specifications
    """
    
    def __init__(self):
        self.endpoints = {}
        self.definitions = {}  # Swagger 2.0 schema definitions, for request-body schemas
        self.api_categories = {}
        
        # Load API specifications synchronously during init
        self._load_api_specifications()
    
    def _load_api_specifications(self):
        """Load the endpoints from every spec file"""
        for file_path, data in spec_files():
            try:
                if "_postman_id" in data.get("info", {}):
                    self._parse_postman_items(data.get('item', []))
                else:
                    self._load_openapi_spec(data)
            except Exception as e:
                logger.error(f"Error loading {file_path}: {e}")
        logger.info(f"Total endpoints loaded: {len(self.endpoints)}")
    
    def _load_openapi_spec(self, spec):
        """Add the operations of an OpenAPI/Swagger spec"""
        self.definitions.update(spec.get('definitions', {}))
        for path, methods in spec.get('paths', {}).items():
            for method, details in methods.items():
                if method.lower() in ['get', 'post', 'put', 'delete', 'patch']:
                    endpoint_name = details.get('operationId', f"{method}_{path}").replace('/', '_')
                    self.endpoints[endpoint_name] = {
                        "method": method.upper(),
                        "url": path,
                        "description": details.get('summary', details.get('description', '')),
                        "category": details.get('tags', ['general'])[0] if details.get('tags') else 'general',
                        "parameters": self._parse_openapi_parameters(details),
                        # Swagger 2.0 "in: body" schema (usually a $ref into self.definitions)
                        "body_schema": next((p.get('schema') for p in details.get('parameters', [])
                                             if isinstance(p, dict) and p.get('in') == 'body'), None),
                        "mcp_enabled": True,
                        "mcp_name": endpoint_name.lower(),
                        # the coding agent uses only Swagger operations: templated paths, real schemas
                        "source": "swagger",
                    }
    
    def _parse_postman_items(self, items, category='general'):
        """Recursively parse Postman collection items"""
        for item in items:
            if 'item' in item:
                # It's a folder, recurse
                self._parse_postman_items(item['item'], item.get('name', category))
            elif 'request' in item:
                # It's a request
                request = item['request']
                endpoint_name = item.get('name', 'Unknown').replace(' ', '_')
                
                self.endpoints[endpoint_name] = {
                    "method": request.get('method', 'GET'),
                    "url": self._extract_postman_url(request),
                    "description": item.get('description', ''),
                    "category": category,
                    "parameters": self._extract_postman_parameters(request),
                    "mcp_enabled": True,
                    "mcp_name": endpoint_name.lower()
                }
    
    def _extract_postman_url(self, request) -> str:
        """Extract URL from Postman request"""
        url = request.get('url', {})
        if isinstance(url, str):
            return url
        elif isinstance(url, dict):
            path = url.get('path', [])
            if isinstance(path, list):
                return '/' + '/'.join(path)
            return url.get('raw', '')
        return ''
    
    def _extract_postman_parameters(self, request) -> Dict[str, Any]:
        """Extract parameters from Postman request"""
        params = {}
        
        # Query parameters
        url = request.get('url', {})
        if isinstance(url, dict) and 'query' in url:
            for param in url['query']:
                params[param.get('key')] = {
                    "type": "string",
                    "required": not param.get('disabled', False),
                    "description": param.get('description', '')
                }
        
        # Path variables
        if isinstance(url, dict) and 'variable' in url:
            for var in url['variable']:
                params[var.get('key')] = {
                    "type": "string",
                    "required": True,
                    "description": var.get('description', '')
                }
        
        return params
    
    def _parse_openapi_parameters(self, operation) -> Dict[str, Any]:
        """Parse parameters from OpenAPI operation"""
        params = {}
        
        if 'parameters' in operation:
            for param in operation['parameters']:
                params[param.get('name')] = {
                    "type": param.get('schema', {}).get('type', 'string'),
                    "required": param.get('required', False),
                    "description": param.get('description', ''),
                    "in": param.get('in', 'query')
                }
        
        return params
    
    async def load_specifications(self):
        """Async method to load specifications - for compatibility with main.py"""
        # Since we already load in __init__, this is just a placeholder
        # You could move the loading logic here if you want it to be async
        logger.info(f"Specifications already loaded: {len(self.endpoints)} endpoints")
        return self.endpoints
    
    def search_endpoints(self, query: str) -> List[Tuple[str, int]]:
        """Search for relevant endpoints"""
        if not query:
            return []
        
        # Word order does not matter: compare the sorted words (what fuzzywuzzy's token_sort_ratio did).
        def key(words: str) -> str:
            return " ".join(sorted(words.lower().split()))

        wanted = key(query)
        scored = [(name, round(100 * SequenceMatcher(None, wanted, key(name)).ratio())) for name in self.endpoints]
        scored.sort(key=lambda pair: -pair[1])
        return [(name, score) for name, score in scored[:5] if score > settings.search_threshold]

# ============= ADD THIS TO THE END OF backend/knowledge_base.py =============

    def resolved_body_schema(self, name: str) -> Optional[Dict[str, Any]]:
        """The endpoint's request-body schema with every definition its $refs reach inlined, or None.

        Self-contained, so the Playground editor and the coding agent's validator need nothing else.
        """
        body = (self.endpoints.get(name) or {}).get("body_schema")
        if not body:
            return None
        reached, todo = {}, [body]
        while todo:  # collect every definition reachable from the body schema
            node = todo.pop()
            if isinstance(node, dict):
                ref = node.get("$ref", "")
                if ref.startswith("#/definitions/"):
                    key = ref.split("/")[-1]
                    if key not in reached and key in self.definitions:
                        reached[key] = self.definitions[key]
                        todo.append(reached[key])
                todo.extend(node.values())
            elif isinstance(node, list):
                todo.extend(node)
        return {**body, "definitions": reached}

    async def list_endpoints(self, category=None):
        """List all endpoints"""
        endpoints_list = []
        for name, endpoint in self.endpoints.items():
            endpoint_info = {
                "name": name,
                "method": endpoint.get("method", "GET"),
                "path": endpoint.get("url", "/"),
                "description": endpoint.get("description", ""),
                "category": endpoint.get("category", "general")
            }
            
            # Filter by category if specified
            if category is None or endpoint_info["category"] == category:
                endpoints_list.append(endpoint_info)
        
        return endpoints_list
    
    async def generate_openapi_spec(self, version="3.0"):
        """Generate OpenAPI specification from endpoints"""
        spec = {
            "openapi": f"{version}.0",
            "info": {
                "title": "TCS BaNCS API",
                "version": "1.0.0",
                "description": "TCS BaNCS Banking API Documentation"
            },
            "servers": [
                {
                    "url": "https://demoapps.tcsbancs.com",
                    "description": "BaNCS Demo Server"
                }
            ],
            "paths": {},
            "components": {
                "securitySchemes": {
                    "CustomHeaders": {
                        "type": "apiKey",
                        "in": "header",
                        "name": "entity"
                    }
                }
            }
        }
        
        # Add paths from endpoints
        for name, endpoint in self.endpoints.items():
            path = endpoint.get("url", "/")
            method = endpoint.get("method", "GET").lower()
            
            if path not in spec["paths"]:
                spec["paths"][path] = {}
            
            operation = {
                "summary": endpoint.get("description", name),
                "operationId": name,
                "tags": [endpoint.get("category", "general")],
                "responses": {
                    "200": {
                        "description": "Successful response",
                        "content": {
                            "application/json": {
                                "schema": {"type": "object"}
                            }
                        }
                    },
                    "400": {"description": "Bad request"},
                    "401": {"description": "Unauthorized"},
                    "500": {"description": "Internal server error"}
                }
            }
            
            # Add parameters
            if endpoint.get("parameters"):
                operation["parameters"] = []
                for param_name, param_info in endpoint["parameters"].items():
                    param_spec = {
                        "name": param_name,
                        "in": "path" if "{" + param_name + "}" in path else "query",
                        "required": param_info.get("required", False),
                        "schema": {
                            "type": param_info.get("type", "string")
                        },
                        "description": param_info.get("description", "")
                    }
                    operation["parameters"].append(param_spec)
            
            spec["paths"][path][method] = operation
        
        return spec
