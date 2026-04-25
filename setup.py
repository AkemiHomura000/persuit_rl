from setuptools import find_packages, setup


setup(
    name="pursuit-rl",
    version="0.1.0",
    description="A Gymnasium pursuit-evasion RL environment with SAC training.",
    package_dir={"": "src"},
    packages=find_packages("src"),
    include_package_data=True,
    install_requires=[
        "gymnasium>=0.29,<1.1",
        "stable-baselines3>=2.3,<3.0",
        "numpy>=1.24",
        "matplotlib>=3.7",
        "imageio>=2.31",
        "pillow>=10.0",
        "tensorboard>=2.12",
    ],
    entry_points={
        "console_scripts": [
            "pursuit-train=pursuit_rl.experiments.train:main",
            "pursuit-evaluate=pursuit_rl.experiments.evaluate:main",
            "pursuit-visualize=pursuit_rl.experiments.visualize:main",
        ]
    },
)
