from gymnasium.envs.registration import register

register(
    id="CustomCoin-v0",
    entry_point="custom_coin_env.envs:CustomCoinEnv"
)
