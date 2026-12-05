import asyncio
from fastapi import FastAPI, HTTPException
from pathlib import Path
from pydantic import BaseModel
from starlette.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

# 创建一个 FastAPI 应用实例
app = FastAPI()


# 定义数据模型
class Item(BaseModel):
    name: str
    price: float
    is_offer: bool | None = None


# POST 请求接收 JSON 数据
@app.post("/items/return", summary="返回 Pydantic 模型实例")
async def create_item(item: Item):
    return item


@app.delete("/items/{item_id}", summary="抛出异常")
async def read_item(item_id: int):
    if item_id == 42:
        raise HTTPException(status_code=404, detail="Item 找不到")
    return {"item_id": item_id}


async def generate_stream():
    # 模拟流式输出（逐字返回）
    words = ["你", "好", "，", "这", "是", "流", "式", "响", "应"]
    for word in words:
        await asyncio.sleep(0.5)
        yield word.encode("utf-8")  # 流式输出需返回字节流


@app.get("/stream")
async def stream_response():
    return StreamingResponse(generate_stream(), media_type="text/event-stream")
# 当前文件目录
BASE_DIR = Path(__file__).parent
print("当前文件目录：", BASE_DIR)
static_dir = BASE_DIR / "static"

# 挂载静态文件
# 第一个参数：所有以 /static 开头的请求都交给这个模块处理
# 第二个参数：指定静态文件的存放目录
# 第三个参数：给挂载点起个名字（路由的名字）
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
