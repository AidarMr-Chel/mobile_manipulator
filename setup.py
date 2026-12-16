from setuptools import setup

setup(
    name="mobile_manipulator",
    version="0.1.0",
    packages=["mobile_manipulator"],
    package_data={"mobile_manipulator": ["navigation/*.rviz", "navigation/*.xml", "navigation/*.yaml", "model/robot.sdf", "model/ROBOTIS-LICENSE", "model/meshes/*/*.stl"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/mobile_manipulator"]),
        ("share/mobile_manipulator", ["package.xml"]),
    ],
    entry_points={"console_scripts": ["experiment = mobile_manipulator.experiment:main",
                                     "nav_demo = mobile_manipulator.nav_demo:main"]},
)
