import asyncio
from simul_interpreter.events import EventBus, Segment, Translation

def test_callback_subscription_receives_events():
    bus = EventBus()
    got = []
    bus.subscribe(Segment, Translation, callback=got.append)
    asyncio.run(bus.publish(Segment(1, "你好", True, 0.0, 0.5)))
    asyncio.run(bus.publish(Translation(1, "Hello", True, "你好")))
    assert [type(e).__name__ for e in got] == ["Segment", "Translation"]
    assert got[1].text == "Hello"
