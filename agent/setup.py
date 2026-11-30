from setuptools import setup

setup(
    name="compilerinfra-agent",
    version="0.6.0",
    py_modules=["compilerinfra_agent"],
    packages=["compilerinfra_dev"],
    package_data={"compilerinfra_dev": ["skills/*.md"]},
    entry_points={
        "console_scripts": [
            "compilerinfra-agent = compilerinfra_agent:main",
            "compilerinfra-dev = compilerinfra_agent:cli",
        ]
    },
)
