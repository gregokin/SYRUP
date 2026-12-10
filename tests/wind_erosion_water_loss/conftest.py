def pytest_configure(config):
    config.addinivalue_line("markers", "cuda: requires actual selected CUDA hardware; an unavailable backend is not qualification")
