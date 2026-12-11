import asyncio
import websockets
import json

async def run_client():
    async with websockets.connect("ws://127.0.0.1:8000/ws/realtime") as ws:
        await ws.send(json.dumps({"type": "text", "text": "I am going to school"}))
        response = await ws.recv()
        print(response)

if __name__ == "__main__":
    asyncio.run(run_client())
