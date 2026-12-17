import gymnasium

gymnasium.register(
    id="ADAM_U_MULTI_GEAR_ASSEMBLY",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.adam_u_gears_assembly_env_cfg:FactoryGearEnvCfg"},
)
