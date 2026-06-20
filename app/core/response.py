from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict

# 声明一个泛型占位符 T。
T = TypeVar("T")


# 继承 BaseModel，获得 Pydantic 模型能力：
# 字段类型校验
# model_dump() 转 dict
# model_dump_json() 转 JSON 字符串
# 配合 FastAPI 自动生成接口文档 schema
# 继承 Generic[T] 表示这个类支持泛型。
class Result(BaseModel, Generic[T]):
    """对齐 Java 项目的统一响应结构：Result<T>。"""

    # populate_by_name=True : 允许用字段名来创建模型对象。
    model_config = ConfigDict(populate_by_name=True)

    code: int
    message: str
    data: T | None = None

    # @classmethod 表示这是一个类方法
    # 类方法第一个参数是 cls，代表当前类
    # 这里的 cls 基本可以理解成 Result 本身
    # 类似 Java 里的 static 工厂方法，但 Python 会把当前类传进来
    @classmethod
    # 返回值写成 "Result[T]" 是前向引用
    # 原因：此时 Result 类还在定义过程中，类名 Result 还没有完全创建完成
    # 如果直接写 -> Result[T]，某些情况下会 NameError
    # 加引号后，Python 不会立即解析这个类型注解
    # IDE、类型检查器、Pydantic 或 typing.get_type_hints() 需要时才会解析它
    def success(cls, data: T | None = None) -> "Result[T]":
        return cls(code=0, message="success", data=data)

    @classmethod
    def fail(cls, message: str, code: int = 500) -> "Result[None]":
        return cls(code=code, message=message, data=None)
