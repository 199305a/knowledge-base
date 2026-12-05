"""
JSON 格式化工具模块

提供统一的 JSON 序列化和格式化功能，确保项目中 JSON 输出的一致性
"""

import json
from bson.objectid import ObjectId
from typing import Any


class CustomJSONEncoder(json.JSONEncoder):
    """
    自定义 JSON 编码器，支持更多数据类型
    """

    def default(self, obj):
        if isinstance(obj, ObjectId):
            return str(obj)
        return super().default(obj)


def format_json(data: Any, indent: int = 4, ensure_ascii: bool = False) -> str:
    return json.dumps(
        data, indent=indent, ensure_ascii=ensure_ascii, cls=CustomJSONEncoder
    )
