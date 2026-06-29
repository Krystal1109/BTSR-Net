from mmengine.config import Config
from mmengine.runner import Runner

import custom_datasets.vaihingen
import custom_hooks.pretty_logger_hook
import custom_models.my_encoder_decoder
import custom_models.unetformer_segmentor
import custom_datasets.transforms
import custom_models.logcan_allinone
import custom_models.seaformer_allinone
import custom_models.bevanet_allinone
import custom_models.efficientvit_allinone

def main():

    cfg = Config.fromfile('configs/comp_vaihingen/fcn_unet_vaihingen.py')

    runner = Runner.from_cfg(cfg)

    runner.train()

if __name__ == '__main__':
    main()
