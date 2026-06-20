from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.response import Result


# 继承 Exception
class BusinessError(Exception):
    """业务异常。用于主动返回可读错误。"""

    # __init__：初始化方法，类似 Java 构造器
    # code 有默认值，所以创建 BusinessError 时可以只传 message
    def __init__(self, message: str, code: int = 400):
        self.message = message
        self.code = code
        # 调用父类 Exception 的初始化方法
        # 类似 Java 的 super(message)
        super().__init__(message)


# 接收 FastAPI 应用对象
# 给这个 app 注册全局异常处理逻辑
def register_exception_handlers(app: FastAPI) -> None:
    # 当抛出 BusinessError 异常时，执行此方法
    @app.exception_handler(BusinessError)
    # _ : 表示接收一个不会在后续代码逻辑使用的参数
    async def business_error_handler(_: Request, exc: BusinessError) -> JSONResponse:
        return JSONResponse(
            # todo： 200 等状态码后续建议提取为常量
            status_code=200,
            # 使用model_dump()方法把模型对象转为字典
            # JSONResponse 的 content 需要可 JSON 序列化的数据
            # Result.fail(...) 返回的是 Pydantic 模型对象
            # model_dump() 把模型对象转成 dict
            content=Result.fail(message=exc.message, code=exc.code).model_dump(),
        )

    # 当抛出 RequestValidationError 异常时，执行此方法
    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(_: Request, exc: RequestValidationError) -> JSONResponse:
        # exc.errors() 返回参数校验错误列表
        # 如果列表不为空，就取第一条错误；如果为空，就使用空字典
        first_error = exc.errors()[0] if exc.errors() else {}
        # first_error 是一个字典
        # 尝试获取 msg 字段，如果获取不到，则默认为 "请求参数错误"
        # 注：dict.get() 返回类型是 Any 或 Optional[Any]
        message = first_error.get("msg", "请求参数错误")
        return JSONResponse(
            status_code=422,
            # 使用str()把错误信息转为字符串
            content=Result.fail(message=str(message), code=422).model_dump(),
        )
