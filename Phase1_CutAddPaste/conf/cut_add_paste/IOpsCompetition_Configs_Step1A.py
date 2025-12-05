class Config(object):
    def __init__(self):
        self.dataset = 'IOpsCompetition'
        self.tcn_num_channels = [32, 64, 128] 
        self.kernel_size = 3
        self.weight = 2e-3
        self.dropout = 0.45 
        self.projection_head_hidden_dim = 256
        
        self.window_size = 32
        self.time_step = 32
        self.num_epoch = 300 
        self.lr = 1e-4
        self.batch_size = 512
        self.input_channels = 1 
        self.drop_last = False
        self.trend_rate = 1
        self.rate = 0.6
        self.cut_rate = 9
        self.detect_nu = 0.0015
        self.threshold_determine = 'floating'
        self.beta1 = 0.9
        self.beta2 = 0.99
        self.project = 2 

