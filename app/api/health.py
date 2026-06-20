from fastapi import APIRouter


# 创建当前模块的路由对象
# prefix="/health" 表示这个文件里的所有接口路径都以 /health 开头
# tags=["health"] 表示这些接口在 Swagger 文档中归到 health 分组
router = APIRouter(prefix="/health", tags=["health"])


# 注册 GET 接口
# 因为 router 的 prefix 是 /health，这里路径是 ""，所以最终接口路径是 GET /health
@router.get("")
async def health() -> dict[str, str]:
    # 返回一个字典
    # FastAPI 会自动把 dict 转成 JSON 响应
    return {"status": "ok", "service": "platform-kb-ai-service"}