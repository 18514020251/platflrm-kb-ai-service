import logging


import logging


# 配置日志
def configure_logging(level: str = "INFO") -> None:
    # basicConfig：对 logging 做基础配置，设置日志级别和输出格式
    logging.basicConfig(

        # 获取日志级别
        # -- -- -- -- -- -- -- -- --
        # getattr(object, name, default)
        # object：要查找的对象，这里是 logging 模块
        # name：属性名，例如 "DEBUG"、"INFO"
        # default：如果属性不存在，返回的默认值
        # -- -- -- -- -- -- -- -- --
        # level.upper()：把传入的日志级别转成大写，例如 "info" -> "INFO"
        # getattr(logging, level.upper(), logging.INFO)：从 logging 中取对应日志级别
        # 如果取不到，就默认使用 logging.INFO
        level=getattr(logging, level.upper(), logging.INFO),

        # 定义日志输出格式
        # asctime：时间
        # levelname：日志级别
        # name：logger 名称，通常是模块名
        # message：日志内容
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )