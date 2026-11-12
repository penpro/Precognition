def get_adapter(name: str):
    if name == "mock":
        from .mock import MockAdapter
        return MockAdapter()
    if name in ("sdxl", "sdxl-base-1.0"):
        from .sdxl import SDXLAdapter
        return SDXLAdapter()
    raise ValueError(f"unknown model adapter: {name}")
