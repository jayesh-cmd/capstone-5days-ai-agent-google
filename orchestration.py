import asyncio
from brain import brain

async def start_chat_mode():
    print("Chat mode started. Type your messages.")

    while True:
        msg = input("\nYou: ")
        reply = await brain(msg)
        print("\nAgent:", reply)

def main():
    print("\n Starting Chat Mode Only")
    asyncio.run(start_chat_mode())

if __name__ == "__main__":
    main()