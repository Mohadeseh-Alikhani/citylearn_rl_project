# ==========================================
# Author: Mohadeseh Alikhani
# Project: Smart Urban Energy Management using Deep Reinforcement Learning in CityLearn
# Year: 2026
# ==========================================

from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet


def make_citylearn_env(
    dataset_name: str = "citylearn_challenge_2022_phase_1"
):
   
    schema = DataSet.get_schema(dataset_name)

    env = CityLearnEnv(
        schema=schema,
        central_agent=True
    )

    return env


'''def make_citylearn_env(
    dataset_name: str = "citylearn_challenge_2022_phase_1",  
    central_agent: bool = True,
    no_pv: bool = False,
):

    schema = DataSet.get_schema(dataset_name)

    # -----------------------------
    # Disable PV at schema level
    # -----------------------------
    if no_pv:
        for b in schema["buildings"].values():
            attrs = b.get("attributes", {})

            if "solar_power_capacity" in attrs:
                attrs["solar_power_capacity"] = 0.0

            if "solar_generation" in attrs:
                attrs["solar_generation"] = [
                    0.0 for _ in attrs["solar_generation"]
                ]

    env = CityLearnEnv(
        schema=schema,
        central_agent=central_agent,
    )

    # -----------------------------
    # Force disable PV (important)
    # -----------------------------
    if no_pv:
        for b in env.buildings:
            sim = b.energy_simulation
            if hasattr(sim, "solar_generation"):
                sim.solar_generation = [
                    0.0 for _ in sim.solar_generation
                ]

    return env'''





