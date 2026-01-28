import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
from tensorflow import keras
from tensorflow.keras.models import *
from tensorflow.keras.layers import *
from tensorflow.keras import backend as K

# Loss function from original notebook
def custom_loss(y_true, y_pred):
    loss = (-1)*(K.square(1 - y_pred) * y_true * K.log(K.clip(y_pred, K.epsilon(), 1)) + K.square(y_pred) * (1 - y_true) * K.log(K.clip(1 - y_pred, K.epsilon(), 1)))
    return K.mean(loss)

def TrackNet3(input_height, input_width): 
    # NCHW Architecture (Original)
    imgs_input = Input(shape=(9, input_height, input_width))
    
    # Layer1
    x = Conv2D(64, (3, 3), kernel_initializer='random_uniform', padding='same', data_format='channels_first')(imgs_input)
    x = Activation('relu')(x)
    x = BatchNormalization(axis=1)(x)
    # Layer2
    x = Conv2D(64, (3, 3), kernel_initializer='random_uniform', padding='same', data_format='channels_first')(x)
    x = Activation('relu')(x)
    x1 = BatchNormalization(axis=1)(x)
    # Layer3
    x = MaxPooling2D((2, 2), strides=(2, 2), data_format='channels_first')(x1)
    # Layer4
    x = Conv2D(128, (3, 3), kernel_initializer='random_uniform', padding='same', data_format='channels_first')(x)
    x = Activation('relu')(x)
    x = BatchNormalization(axis=1)(x)
    # Layer5
    x = Conv2D(128, (3, 3), kernel_initializer='random_uniform', padding='same', data_format='channels_first')(x)
    x = Activation('relu')(x)
    x2 = BatchNormalization(axis=1)(x)
    # Layer6
    x = MaxPooling2D((2, 2), strides=(2, 2), data_format='channels_first')(x2)
    # Layer7
    x = Conv2D(256, (3, 3), kernel_initializer='random_uniform', padding='same', data_format='channels_first')(x)
    x = Activation('relu')(x)
    x = BatchNormalization(axis=1)(x)
    # Layer8
    x = Conv2D(256, (3, 3), kernel_initializer='random_uniform', padding='same', data_format='channels_first')(x)
    x = Activation('relu')(x)
    x = BatchNormalization(axis=1)(x)
    # Layer9
    x = Conv2D(256, (3, 3), kernel_initializer='random_uniform', padding='same', data_format='channels_first')(x)
    x = Activation('relu')(x)
    x3 = BatchNormalization(axis=1)(x)
    # Layer10
    x = MaxPooling2D((2, 2), strides=(2, 2), data_format='channels_first')(x3)
    # Layer11
    x = Conv2D(512, (3, 3), kernel_initializer='random_uniform', padding='same', data_format='channels_first')(x)
    x = Activation('relu')(x)
    x = BatchNormalization(axis=1)(x)
    # Layer12
    x = Conv2D(512, (3, 3), kernel_initializer='random_uniform', padding='same', data_format='channels_first')(x)
    x = Activation('relu')(x)
    x = BatchNormalization(axis=1)(x)
    # Layer13
    x = Conv2D(512, (3, 3), kernel_initializer='random_uniform', padding='same', data_format='channels_first')(x)
    x = Activation('relu')(x)
    x = BatchNormalization(axis=1)(x)
    
    # Layer14
    x = concatenate([UpSampling2D((2, 2), data_format='channels_first')(x), x3], axis=1)
    # Layer15
    x = Conv2D(256, (3, 3), kernel_initializer='random_uniform', padding='same', data_format='channels_first')(x)
    x = Activation('relu')(x)
    x = BatchNormalization(axis=1)(x)
    # Layer16
    x = Conv2D(256, (3, 3), kernel_initializer='random_uniform', padding='same', data_format='channels_first')(x)
    x = Activation('relu')(x)
    x = BatchNormalization(axis=1)(x)
    # Layer17
    x = Conv2D(256, (3, 3), kernel_initializer='random_uniform', padding='same', data_format='channels_first')(x)
    x = Activation('relu')(x)
    x = BatchNormalization(axis=1)(x)
    
    # Layer18
    x = concatenate([UpSampling2D((2, 2), data_format='channels_first')(x), x2], axis=1)
    # Layer19
    x = Conv2D(128, (3, 3), kernel_initializer='random_uniform', padding='same', data_format='channels_first')(x)
    x = Activation('relu')(x)
    x = BatchNormalization(axis=1)(x)
    # Layer20
    x = Conv2D(128, (3, 3), kernel_initializer='random_uniform', padding='same', data_format='channels_first')(x)
    x = Activation('relu')(x)
    x = BatchNormalization(axis=1)(x)
    
    # Layer21
    x = concatenate([UpSampling2D((2, 2), data_format='channels_first')(x), x1], axis=1)
    # Layer22
    x = Conv2D(64, (3, 3), kernel_initializer='random_uniform', padding='same', data_format='channels_first')(x)
    x = Activation('relu')(x)
    x = BatchNormalization(axis=1)(x)
    # Layer23
    x = Conv2D(64, (3, 3), kernel_initializer='random_uniform', padding='same', data_format='channels_first')(x)
    x = Activation('relu')(x)
    x = BatchNormalization(axis=1)(x)
    
    # Layer24
    x = Conv2D(3, (1, 1), kernel_initializer='random_uniform', padding='same', data_format='channels_first')(x)
    output = Activation('sigmoid')(x)
    
    model = Model(imgs_input, output)
    return model
