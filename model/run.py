import sys
from logging import getLogger
from recbole.utils import init_logger, init_seed, set_color, get_flops, get_environment
from recbole.trainer import Trainer
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.data.transform import construct_transform

from model import Titans4Rec

if __name__ == '__main__':

    # Load configuration: model=Titans4Rec, plus all your hyperparams in config.yaml
    config = Config(model=Titans4Rec, config_file_list=['config.yaml'])
    init_seed(config['seed'], config['reproducibility'])
    
    # Initialize logger
    init_logger(config)
    logger = getLogger()
    logger.info(sys.argv)
    logger.info(config)

    # Prepare dataset
    dataset = create_dataset(config)
    logger.info(dataset)

    # Split into train / validation / test
    train_data, valid_data, test_data = data_preparation(config, dataset)

    # Re-seed before model init
    init_seed(config["seed"] + config["local_rank"], config["reproducibility"])
    model = Titans4Rec(config, train_data.dataset).to(config['device'])
    logger.info(model)

    # Build trainer
    trainer = Trainer(config, model)

    # Train
    best_valid_score, best_valid_result = trainer.fit(
        train_data, valid_data, show_progress=config["show_progress"]
    )
    # Evaluate
    test_result = trainer.evaluate(
        test_data, show_progress=config["show_progress"]
    )
    
    # Log environment
    environment_tb = get_environment(config)
    logger.info(
        "The running environment of this training is as follows:\n"
        + environment_tb.draw()
    )

    logger.info(set_color("best valid  ", "yellow") + f": {best_valid_result}")
    logger.info(set_color("test result", "yellow") + f": {test_result}")
