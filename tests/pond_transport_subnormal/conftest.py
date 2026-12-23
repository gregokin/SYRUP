def pytest_configure(config):
    config.addinivalue_line("markers", "cuda: real CUDA qualification; no unavailable-backend skips")
