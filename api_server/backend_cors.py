# def get_numbers_return():
#     result = []
#     for i in range(5):
#         result.append(i)  # 先把所有数据存到列表里
#     return result  # 一次性返回整个列表 [0, 1, 2, 3, 4]


# # 调用
# nums = get_numbers_return()
# print(nums)  # [0, 1, 2, 3, 4]


import asyncio
from fastapi import BackgroundTasks, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

app = FastAPI()


# 2. 跨域
app.add_middleware(
    CORSMiddleware,  # 启用跨域中间件
    allow_origins=["*"],  # 允许所有来源（任何网页都能调用）
    allow_credentials=True,  # 允许携带 Cookie
    allow_methods=["*"],  # 允许所有请求方式（GET/POST等）
    allow_headers=["*"],  # 允许所有请求头
)


# 3. 定义生成器函数
# 用 `async def` 定义，内部通过 `yield` 逐次返回数据（而非 `return` 一次性返回）；
# 每次 `yield` 都会向客户端推送一段数据，直到循环结束；
async def event_generator():
    # 模拟推5条消息，每秒1条
    for i in range(5):
        yield f"消息 {i+1}"
        await asyncio.sleep(1)


@app.get("/simple_stream")
async def simple_stream():
    # ✅ 核心：StreamingResponse + media_type=text/event-stream
    return StreamingResponse(event_generator(), media_type="text/event-stream")


# 3. 定义字典:
# key:会话id session_id
# value:异步队列
task_queues = {}
# 4. 定义异步耗时任务：直接往队列丢数据


# 4、接口接收session_id参数
@app.get("/stream/{session_id}")
async def stream_by_session(session_id: str):

    # 3. 定义生成器函数
    async def event_generator():

        # 获取当前会话的队列（没有则等待任务创建）
        while session_id not in task_queues:
            await asyncio.sleep(0.1)
        queue = task_queues[session_id]
        # 从队列中获取数据
        while True:
            msg = await queue.get()
            if msg is None:
                break
            yield f"data: {msg}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# 4. 定义异步耗时任务：直接往队列丢数据
async def long_task(session_id: str, query: str = ""):
    # 为当前会话创建专属队列
    queue = asyncio.Queue()
    task_queues[session_id] = queue
    # 模拟5秒处理，每秒生成1条结果并丢进队列
    # 按查询词生成5条结果，每秒1条丢进队列
    for i in range(5):
        progress_msg = {
            "event": "progress",
            "data": f"【{query}】的第{i+1}段回答:xxx{i+1}",
        }
        await queue.put(progress_msg)  # 进度消息入队
        await asyncio.sleep(1)

    # 任务完成，往队列丢完成消息
    complete_msg = {
        "event": "complete",
        "data": f"【{session_id}】查询完成！所有结果已返回",
    }
    await queue.put(complete_msg)


# 5. 定义请求体模型
class QueryRequest(BaseModel):
    query: str
    session_id: str


# 6. 提交任务接口：post形式
@app.post("/submit_query")
async def submit_query(req: QueryRequest, background_tasks: BackgroundTasks):
    # 把查询词和会话ID传给后台任务
    background_tasks.add_task(long_task, req.session_id, req.query)
    return {"message": "任务已启动", "session_id": req.session_id}


# 5. 提交任务接口
@app.get("/submit/{session_id}")
async def submit_task(session_id: str, background_tasks: BackgroundTasks):

    background_tasks.add_task(long_task, session_id)
    return {"message": "任务已启动", "session_id": session_id}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8004)
