from __future__ import print_function, division

from random import random

import tensorflow as tf
from keras.layers import Input, Dense, Reshape, Flatten, Dropout
from keras.layers import BatchNormalization, Activation, ZeroPadding2D
from keras.layers.advanced_activations import LeakyReLU
from keras.layers.convolutional import UpSampling2D, Conv2D
from keras.models import Sequential, Model
from keras.optimizers import Adam
from keras import regularizers
import keras.backend as K
import matplotlib.pyplot as plt
import scipy.io as sio
import sys
import os
import numpy as np
from keras.optimizers import RMSprop, Adam
from numpy import maximum, pad
from tensorflow import keras
from keras import regularizers
from tensorflow.keras.layers import Input, Conv1D, Flatten, Dense, Conv2DTranspose, Reshape, Lambda, LeakyReLU, ReLU, \
    Embedding, Concatenate, BatchNormalization
from tensorflow.keras.layers import Input, Conv1D, Flatten, Dense, Conv2DTranspose, Reshape, Lambda, LeakyReLU, ReLU, \
    Embedding, Concatenate, BatchNormalization
from tensorflow.keras.models import Model
from tensorflow.keras import backend as K
# from tensorflow import pad, maximum, random, int3
from scipy.fftpack import fft, fftshift, ifft
from scipy.fftpack import fftfreq
from sklearn import preprocessing
from torch import nn
import torch
from torch import nn

Tensor = torch.FloatTensor
from torch.autograd import Variable
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import wasserstein_distance
import numpy.linalg as LA
from scipy.stats import wasserstein_distance
import math

mm = MinMaxScaler()
criterion_freq = nn.BCELoss()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PATH = 'right.mat'
data = sio.loadmat(PATH)
train_data = data['a']
train_data = train_data.swapaxes(1, 2)
train_data = train_data[:, :, :]
all_data = np.zeros((1380, 551, 70))
train_data = np.array(train_data)
print(train_data.shape)
for i in range(70):
    train_data1 = train_data[:, :, i:i + 1]
    newdata = np.squeeze(train_data1, axis=2)
    newdata = preprocessing.MaxAbsScaler().fit_transform(newdata)
    newdata = np.expand_dims(newdata, axis=2)
    print(newdata.shape)
    newdata = np.array(newdata)
    all_data[:, :, i:i + 1] = newdata
print(all_data.shape)
x = all_data
X = []
F7 = x[:, :, 5:6]
F4 = x[:, :, 11:12]
P3 = x[:, :, 45:46]
Pz = x[:, :, 47:48]
P4 = x[:, :, 49:50]
#X = X + [F7, F4, P3, Pz, P4]
X = X + [F7]
x = np.array(X)
x = x.swapaxes(0, 3)
x = np.squeeze(x, axis=0)
X_train = x.reshape(1380, 551, 1)

x = X_train





def apply_phaseshuffle(args):
    x, rad = args
    pad_type = 'reflect'
    b, x_len, nch = x.get_shape().as_list()
    phase = random.uniform([], minval=-rad, maxval=rad + 1, dtype=torch.int32)
    pad_l = maximum(phase, 0)
    pad_r = maximum(-phase, 0)
    phase_start = pad_r
    x = pad(x, [[0, 0], [pad_l, pad_r], [0, 0]], mode=pad_type)

    x = x[:, phase_start:phase_start + x_len]
    x.set_shape([b, x_len, nch])

    return x


def Conv1DTranspose(input_tensor, filters, kernel_size, strides=2, padding='same'
                    , name='1DTConv', activation='relu'):
    x = Conv2DTranspose(filters=filters, kernel_size=(1, kernel_size), strides=(1, strides), padding=padding,
                        name=name, activation=activation)(K.expand_dims(input_tensor, axis=1))
    x = K.squeeze(x, axis=1)
    return x


def clip_layer(**kwargs):
    def layer_c(x):
        return tf.image.resize_with_crop_or_pad(x, 1, 551)

    return Lambda(layer_c, **kwargs)


class GAN():
    def __init__(self, ):
        super(GAN, self).__init__()
        self.eeg_rows = 551
        self.eeg_cols = 1
        self.eeg_shape = (self.eeg_rows, self.eeg_cols)
        self.latent_dim = 551
        self.z_dim = 551
        self.batch_size = 128
        self.gp_weight = 4.0
        self.ap = 0.1
        # d_optimizer = keras.optimizers.Adam(learning_rate=0.0004)
        # g_optimizer = keras.optimizers.Adam(learning_rate=0.0004)
        d_optimizer = keras.optimizers.Adam(learning_rate=0.0004)
        g_optimizer = keras.optimizers.Adam(learning_rate=0.0004)
        # Build and compile the discriminator        self.discriminator = self.build_discriminator(is_training=True)
        use_batch_norm = False

        self.phaseshuffle_samples = 0
        self.generator = self.generator(self.latent_dim, use_batch_norm=use_batch_norm)
        self.discriminator = self.discriminator(self.phaseshuffle_samples)

        self.d_optimizer = d_optimizer
        self.g_optimizer = g_optimizer
        self.d_loss_fn = self.discriminator_loss
        self.g_loss_fn = self.generator_loss
        self.d_steps = 5

        '''
        self.discriminator.compile(loss='binary_crossentropy',
                               optimizer=tf.keras.optimizers.Adam(learning_rate=0.0004),
                               metrics=['accuracy'])
        '''



    def discriminator_loss(self, real_img, fake_img):
        real_loss = tf.reduce_mean(real_img)
        fake_loss = tf.reduce_mean(fake_img)
        return fake_loss - real_loss

        # Define the loss functions to be used for generator

    def generator_loss(self, fake_img):
        return -tf.reduce_mean(fake_img)

    def gradient_penalty(self, batch_size, real_images, fake_images):
        """ Calculates the gradient penalty.

        This loss is calculated on an interpolated image
        and added to the discriminator loss.
        """
        # get the interplated image

        alpha = tf.random.normal([batch_size, 1, 1], 0.0, 1.0)
        diff = fake_images - real_images
        interpolated = real_images + alpha * diff
        with tf.GradientTape() as gp_tape:
            gp_tape.watch(interpolated)
            # 1. Get the discriminator output for this interpolated image.
            pred = self.discriminator(interpolated, training=True)

        # 2. Calculate the gradients w.r.t to this interpolated image.
        grads = gp_tape.gradient(pred, [interpolated])[0]
        # 3. Calcuate the norm of the gradients
        norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=[1, 2]))
        gp = tf.reduce_mean((norm - 1.0) ** 2)
        return gp


    def ncosine_similarity(self,tensor1, tensor2,epsilon=1e-8):
        # Normalize tensors
        norm_tensor1 = tf.norm(tensor1, axis=-1, keepdims=True)
        norm_tensor2 = tf.norm(tensor2, axis=-1, keepdims=True)

        # Compute cosine similarity
        similarity = tf.reduce_sum(tensor1 * tensor2, axis=-1) / (norm_tensor1 * norm_tensor2 + epsilon)
        return similarity

    def anti_collapse_regularizer(self,z1, z2, fake_feats_z1, fake_feats_z2):
        # Compute cosine similarity
        cos_fake_feats = self.ncosine_similarity(fake_feats_z1, fake_feats_z2)
        cos_z = self.ncosine_similarity(z1, z2)

        # Compute regularizer
        regularizer = tf.reduce_mean((1 - cos_fake_feats) / (1 - cos_z))

        return regularizer

    def generator(self, z_dim,
                  use_batch_norm=False
                  ):

        generator_filters = [1024, 512, 256, 128, 64]
        generator_input = Input(shape=(551,), name='generator_input')
        x = generator_input

        x = Dense(600, name='generator_input_dense')(x)
        x = Reshape((30, 20), name='generator_input_reshape')(x)

        # if use_batch_norm == True:
        x = BatchNormalization()(x)
        x = ReLU()(x)
        #   x = Concatenate()([x, label_em])

        for i in range(4):
            x = Conv1DTranspose(
                input_tensor=x
                , filters=generator_filters[i + 1]

                , kernel_size=25
                , strides=1
                , padding='same'
                , name=f'generator_Tconv_{i}'
                , activation='relu'
            )
            # if use_batch_norm == True:
            x = BatchNormalization()(x)
        #
        x = Conv1DTranspose(
            input_tensor=x
            , filters=1

            , kernel_size=25
            , strides=20
            , padding='same'
            , name='generator_Tconv_4'

            , activation='tanh'
        )
        #
        x = Dense(1, kernel_regularizer=regularizers.l2(0.01))(x)
        #  x = Dense(1,                  activity_regularizer=regularizers.l1(0.01))(x)
        x = Reshape((1, 600, 1))(x)
        # x=np.expand_dims(x,axis=2)
        x = clip_layer()(x)
        # x=np.squeeze(x,2)
        x = Reshape((551, 1))(x)
        generator_output = x

        generator = Model([generator_input], generator_output, name='Generator')
        model = Model(inputs=generator_input, outputs=generator_output)
        model.summary()
        return generator

    def discriminator(self, phaseshuffle_samples):

        discriminator_filters = [64, 128, 256, 512, 1024, 2048]

        discriminator_input = Input(shape=(551, 1), name='discriminator_input')
        x = discriminator_input
        for i in range(4):
            x = Conv1D(
                filters=discriminator_filters[i]
                , kernel_size=25
                , strides=1
                , padding='same'
                , name=f'discriminator_conv_{i}'
            )(x)

            x = LeakyReLU(alpha=0.2)(x)
            if phaseshuffle_samples > 0:
                x = Lambda(apply_phaseshuffle)([x, phaseshuffle_samples])

        # layer 4, no phase shuffle
        x = Conv1D(
            filters=discriminator_filters[4]
            , kernel_size=25
            , strides=20
            , padding='same'
            , name=f'discriminator_conv_4'
        )(x)

        x = Flatten()(x)
        # x = Dense(1, kernel_regularizer=regularizers.l2(0.01),

        #                    activity_regularizer=regularizers.l1(0.01))(x)
        discriminator_output = Dense(1)(x)
        discriminator = Model([discriminator_input], discriminator_output, name='Discriminator')
        model = Model(inputs=discriminator_input, outputs=discriminator_output)
        model.summary()
        return discriminator

    def train(self, epochs, batch_size=128, sample_interval=2, ap=0.1):
        valid = np.ones((batch_size, 1))
        fake = np.zeros((batch_size, 1))
        x_plot_loss_g = []
        y_plot_loss_g = []
        x_plot_loss_d = []
        y_plot_loss_d = []
        if not os.path.exists('wavegan551-AR-n-right-1/'):
            os.makedirs('wavegan551-AR-n-right-1/')


        for epoch in range(epochs):
            idx = np.random.randint(0, x.shape[0], batch_size)
            real_images = x[idx]
            d_steps = 5

            for i in range(d_steps):

                random_latent_vectors = tf.random.normal(
                    shape=(batch_size, self.latent_dim))
                with tf.GradientTape() as tape:
                    fake_images = self.generator(random_latent_vectors, training=True)
                    fake_logits = self.discriminator(fake_images, training=True)
                    # Get the logits for real images
                    real_logits = self.discriminator(real_images, training=True)
                    # Calculate discriminator loss using fake and real logits
                    d_cost = self.d_loss_fn(real_img=real_logits, fake_img=fake_logits)
                    # Calculate the gradient penalty
                    # WS= wasserstein_distance(real_images, fake_images)
                    # d_cost1=np.abs(d_cost)
                    # log=math.log( d_cost1)
                    gp = self.gradient_penalty(batch_size, real_images, fake_images)

                    # Add the gradient penalty to the original discriminator loss
                    d_loss = d_cost + gp * self.gp_weight
                    # if np.abs(d_loss) > 0.5:
                    #  self.d_steps = 6
                    # if  np.abs(d_loss)<0.5:
                    #   self.d_steps=5
                    # Get the gradients w.r.t the discriminator loss
                d_gradient = tape.gradient(d_loss, self.discriminator.trainable_variables)
                # Update the weights of the discriminator using the discriminator optimizer
                self.d_optimizer.apply_gradients(
                    zip(d_gradient, self.discriminator.trainable_variables)
                )
            random_latent_vectors = tf.random.normal(shape=(batch_size, self.latent_dim))

            with tf.GradientTape() as tape:
                # Generate fake images using the generator

                generated_images = self.generator(random_latent_vectors, training=True)

                b = generated_images.numpy()

                sio.savemat('wavegan551-AR-n-right-1/%d.mat' % (epoch), {'eeg': b})
                # Get the discriminator logits for fake images
                gen_img_logits = self.discriminator(generated_images, training=True)
                # Calculate the generator loss


                # 反陷入
                z1 = tf.random.normal(shape=(batch_size, self.latent_dim))
                z2 = tf.random.normal(shape=(batch_size, self.latent_dim))

                s1 = self.generator(z1, training=True)
                s2 = self.generator(z2, training=True)
                s1 = tf.squeeze(s1 , axis=2)
                s2 = tf.squeeze(s2 , axis=2)
                epsilon = 1e-10
                norm_s1 = tf.maximum(tf.norm(s1, axis=1, keepdims=True), epsilon)
                norm_s2 = tf.maximum(tf.norm(s2, axis=1, keepdims=True), epsilon)
                s1 = s1 / norm_s1
                s2 = s2 / norm_s2

                ar = self.anti_collapse_regularizer(z1,z2,s1,s2)

                # anti_collapse_regularizer = tf.convert_to_tensor(anti_collapse_regularizer)

                g_loss = self.g_loss_fn(gen_img_logits)

                # loss_freq = wasserstein_distance(Y.detach(), Y2.detach())

                # loss_freq = loss_freq .numpy()
                # print(loss_freq)
                #########################################

                lambda_ar = 1e-3

                a1 = 0.5
                b1 = 1 - a1
                # print(wd)
                # g_loss = g_loss + 1 / anti_collapse_regularizer * lambda_freq2
                # g_loss = g_loss + a*lambda_freq*loss_freq+b*(lambda_freq1*loss_freq3+(1 / anti_collapse_regularizer* lambda_freq2))
                # g_loss = g_loss + a1*lambda_freq * loss_freq + b1*(1 / anti_collapse_regularizer)
                g_loss = g_loss +  (1 / ar * lambda_ar)


            # Get the gradients w.r.t the generator loss
            # g_loss = self.g_loss_fn(gen_img_logits)
            gen_gradient = tape.gradient(g_loss, self.generator.trainable_variables)

            # Update the weights of the generator using the generator optimizer
            self.g_optimizer.apply_gradients(
                zip(gen_gradient, self.generator.trainable_variables)
            )

            d_loss = d_loss.numpy()
            g_loss = g_loss.numpy()
            x_plot_loss_g.append(d_loss)

            y_plot_loss_g.append(g_loss)
            #            sio.savemat('wavegan231-3R-sy/loss.mat', {'d_loss': x_plot_loss_g, 'g_loss': y_plot_loss_g})
            print("epoch:%d [D loss: %f] [G loss: %f]" % (epoch, d_loss, g_loss))
            sio.savemat('wavegan551-AR-n-right-1/loss.mat', {'d_loss': x_plot_loss_g, 'g_loss': y_plot_loss_g})
            # print(errors[-1])



if __name__ == '__main__':
    gan = GAN()
    gan.train(epochs=3000, batch_size=128)

K.clear_session()