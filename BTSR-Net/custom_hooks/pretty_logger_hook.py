# custom_hooks/pretty_logger_hook.py

from mmengine.registry import HOOKS
from mmengine.hooks import LoggerHook


@HOOKS.register_module()
class PrettyTrainInfoHook(LoggerHook):
    """
    一个“安全版”的美化日志 Hook。

    现在它啥也不改，直接继承 mmengine 自带的 LoggerHook，
    所以打印格式还是原来那种
    Epoch(train) [1][50/631] lr: ... loss: ... eta: ...
    但是不会再报错了。

    以后如果你想自定义更好看的进度条，
    我们可以在这个类里面重写 after_train_iter()，
    但一定要小心拿 runner.log_processor 里的信息，
    否则就会像刚才那样 tuple/dict 对不上又炸掉。
    """
    pass
