class Constants:
    LIMIT_ONE = 0.1
    LIMIT_TWO  = 0.05
    LIMIT_THREE = 0.01
    MODEL_PATIENCE = 30
    WEIGHTS_INIT_LOWER = -1
    WEIGHTS_INIT_HIGHER = 1
    BIAS_INIT_LOWER = -0.1
    BIAS_INIT_HIGHER = 0.1
    LEARNING_RATE = 0.05
    TRAINING_DATA_FILE_HEADER = "Epoch Average_Error\n"
    SUCCESS_EARLY_STOP_MESSAGE = "No fails on test set for all 3 limits!"
    FAIL_EARLY_STOP_MESSAGE = "Early stopping!"