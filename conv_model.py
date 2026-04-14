from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, Dropout, GlobalAveragePooling1D, Dense, GlobalMaxPooling1D
from tensorflow.keras.layers import MaxPooling1D, BatchNormalization, Activation, Add, SpatialDropout1D
import tensorflow as tf
import numpy as np
import random 

seed = 1362784321
np.random.seed(seed)
tf.random.set_seed(seed)
random.seed(seed)

class ConvModel:
    def __init__(self, input_shape, num_filters, kernel_size, dilation_rates, dropout_rate, output):

        self.input_shape = input_shape
        self.num_filters = num_filters
        self.kernel_size = kernel_size
        self.dilation_rates = dilation_rates
        self.dropout_rate = dropout_rate
        self.output = output
        # self.strides = strides

    def model(self):

        inputs = Input(shape=self.input_shape)

        x = inputs

        for i in range(len(self.dilation_rates)):

            x = Conv1D(
                filters=self.num_filters[i],
                kernel_size=self.kernel_size,
                padding="same",
                # strides=self.strides[i],
                dilation_rate=self.dilation_rates[i],
                activation=None
            )(x)
            x = BatchNormalization()(x)
            x = Activation('relu')(x)
            x = SpatialDropout1D(0.1)(x)

        x = GlobalAveragePooling1D()(x)

        x = Dense(256)(x)
        x = Activation('relu')(x)
        x = Dropout(0.3)(x)

        x = Dense(128)(x)
        x = Activation('relu')(x)
        x = Dropout(0.3)(x)

        x = Dense(64)(x)
        x = Activation('relu')(x)
        x = Dropout(0.3)(x)

        outputs = Dense(self.output, activation='linear')(x)

        model = Model(inputs, outputs)
        
        return model