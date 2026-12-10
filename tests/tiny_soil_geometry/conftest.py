def pytest_configure(config):
    config.addinivalue_line("markers", "cuda: requires actual CUDA hardware; unavailable backend is not qualification")
