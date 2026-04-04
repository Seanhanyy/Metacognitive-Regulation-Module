from __future__ import print_function, division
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
from tensorflow import keras
from keras import regularizers
from tensorflow.keras.layers import Input, Conv1D, Flatten, Dense, Conv2DTranspose, Reshape, Lambda, LeakyReLU, ReLU, \
    Embedding, Concatenate, BatchNormalization
from tensorflow.keras.layers import Input, Conv1D, Flatten, Dense, Conv2DTranspose, Reshape, Lambda, LeakyReLU, ReLU, \
    Embedding, Concatenate, BatchNormalization,Dropout,Lambda,Conv2D,UpSampling1D,Conv1D,multiply,GaussianNoise
from tensorflow.keras.losses import sparse_categorical_crossentropy

from tensorflow.keras.models import Model
from tensorflow.keras import backend as K
# from tensorflow import pad, maximum, random, int3
from scipy.fftpack import fft, fftshift, ifft
from scipy.fftpack import fftfreq
from sklearn import preprocessing
from tensorflow_core import maximum
from tensorflow_core.python import pad
from tensorflow_core.python.kernel_tests import random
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
#from custom_keras_layers import Bilinear_kernel, clip_layer, mean_zero_layer, UpSampling_1Dcubical
#weights = Bilinear_kernel
n_classes=2
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PATH = 'data3_231f.mat'
data = sio.loadmat(PATH)
train_data = data['eeg']
#train_data = train_data.swapaxes(1, 2)
train_data = train_data[:, :, :]
all_data = np.zeros((2532, 231, 32))
train_data = np.array(train_data)
print(train_data.shape)
for i in range(32):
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
F7 = x[:,:,3:4]
F4 = x[:,:,5:6]
FC1= x[:,:,8:9]
#C3 = x[:,:,12:13]
P3 = x[:,:,21:22]
Pz = x[:,:,22:23]
P4 = x[:,:,23:24]
#X = X + [F7, F4, P3, Pz, P4]
#X = X + [F4, FC1, P3, Pz, P4]
#X = X + [F7, F4, P3, Pz, P4]
X = X + [Pz]
x = np.array(X)
x = x.swapaxes(0, 3)
x = np.squeeze(x, axis=0)
X_train = x.reshape(2532, 231, 1)

x = X_train
print(x.shape)

def UpSampling_2Dcubical(stride, **kwargs):
    def layer(x):
        input_shape = tf.keras.backend.int_shape(x)
        output_shape = (stride * input_shape[1], stride * input_shape[2])
        x = tf.image.resize(x, output_shape, method='bicubic', antialias=False)
        return x

    return Lambda(layer, **kwargs)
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
        pred,label = self.discriminator(interpolated, training=True)

    # 2. Calculate the gradients w.r.t to this interpolated image.
    grads = gp_tape.gradient(pred, [interpolated])[0]
    # 3. Calcuate the norm of the gradients
    norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=[1, 2]))
    gp = tf.reduce_mean((norm - 1.0) ** 2)
    return gp


def apply_phaseshuffle(args):
    x, rad = args
    pad_type = 'reflect'
    b, x_len, nch = x.get_shape().as_list()
    phase = random.uniform([], minval=-rad, maxval=rad + 1, dtype=int32)
    pad_l = maximum(phase, 0)
    pad_r = maximum(-phase, 0)
    phase_start = pad_r
    x = pad(x, [[0, 0], [pad_l, pad_r], [0, 0]], mode=pad_type)

    x = x[:, phase_start:phase_start + x_len]
    x.set_shape([b, x_len, nch])

    return x


def Conv1DLayer(input_tensor, filters, kernel_size, strides=2, padding='same', name='1DConv', activation='relu'):
    x = Conv1D(filters=filters, kernel_size=kernel_size, strides=strides, padding=padding,
               name=name, activation=activation)(input_tensor)
    return x


def clip_layer(**kwargs):
    def layer_c(x):
        return tf.image.resize_with_crop_or_pad(x, 1,231)

    return Lambda(layer_c, **kwargs)

# custom keras layer to perform 1D upsampling in time dimension using cubical interpolation
# this layer will be used in one channel GAN model
def mean_zero_layer(**kwargs):
    def layer_mean(x):
        mu = tf.reduce_mean(tf.reduce_mean(x, axis=2), axis=0)
        x =x-tf.expand_dims(mu, -1)
        return x
    return Lambda(layer_mean, **kwargs)


class GAN():


    def __init__(self, ):
        super(GAN, self).__init__()
        self.eeg_rows = 231
        self.eeg_cols = 1
        self.eeg_shape = (self.eeg_rows, self.eeg_cols)
        self.latent_dim = 231
        self.z_dim = 231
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
            pred = self.discriminator([interpolated], training=True)

        # 2. Calculate the gradients w.r.t to this interpolated image.
        grads = gp_tape.gradient(pred, [interpolated])[0]
        # 3. Calcuate the norm of the gradients
        norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=[1, 2]))
        gp = tf.reduce_mean((norm - 1.0) ** 2)
        return gp

    def compute_kappa(self, xq, y):
        C = []
        for i in range(33):
            t_a = tf.norm([xq[7 * i + 3] - xq[7 * i], y[7 * i + 3] - y[7 * i]])
            t_b = tf.norm([xq[7 * i + 6] - xq[7 * i + 3], y[7 * i + 6] - y[7 * i + 3]])
            P = tf.convert_to_tensor([xq[7 * i], xq[7 * i + 3], xq[7 * i + 6]], dtype=tf.float32)
            P = tf.reshape(P, [3, 1])
            Q = tf.convert_to_tensor([y[7 * i], y[7 * i + 3], y[7 * i + 6]], dtype=tf.float32)
            Q = tf.reshape(Q, [3, 1])
            M = tf.convert_to_tensor([
                [1, -t_a, t_a ** 2],
                [1, 0, 0],
                [1, t_b, t_b ** 2]
            ], dtype=tf.float32)
            a = tf.matmul(tf.linalg.inv(M), P)
            b = tf.matmul(tf.linalg.inv(M), Q)
            kappa = 2 * (a[2] * b[1] - b[2] * a[1]) / tf.pow(a[1] ** 2. + b[1] ** 2., 1.5)
            kappa = tf.abs(kappa)
            C.append(kappa)
        return tf.convert_to_tensor(C, dtype=tf.float32)

    def calculate_loss_bc(self, Y, Y2):
        # Compute frequency domain loss (e.g., mean squared error)
        criterion_loss = tf.keras.losses.BinaryCrossentropy(from_logits=True)
        loss = criterion_loss(Y, Y2)
        return loss

    def compute_fft(self, x, num_fft):
        # Compute FFT and return the absolute value
        fft_result = tf.abs(tf.signal.fft(tf.cast(x, tf.complex64), num_fft))

        return fft_result


    def ncosine_similarity(self, tensor1, tensor2, epsilon=1e-8):
        # Normalize tensors
        norm_tensor1 = tf.norm(tensor1, axis=-1, keepdims=True)
        norm_tensor2 = tf.norm(tensor2, axis=-1, keepdims=True)

        # Compute cosine similarity
        similarity = tf.reduce_sum(tensor1 * tensor2, axis=-1) / (norm_tensor1 * norm_tensor2 + epsilon)
        return similarity

    def anti_collapse_regularizer(self, z1, z2, fake_feats_z1, fake_feats_z2):
        # Compute cosine similarity
        cos_fake_feats = self.ncosine_similarity(fake_feats_z1, fake_feats_z2)
        cos_z = self.ncosine_similarity(z1, z2)

        # Compute regularizer
        an_regularizer = tf.reduce_mean((1 - cos_fake_feats) / (1 - cos_z))

        return an_regularizer

    def generator(self, z_dim,
                  use_batch_norm=False
                  ):


        generator_input = Input(shape=(231,), name='generator_input')
        label = Input(shape=(1,), dtype='int32')
        label_embedding = Flatten()(Embedding(n_classes, 231)(label))
         
        x = multiply([generator_input, label_embedding])


        x = Dense(1024, name='generator_input_dense')(x)
        x = Dense(128 * 60 )(x)
        x = BatchNormalization()(x)
        x = Reshape((128, 60))(x)

        x = UpSampling1D(size=2)(x)

        x = Conv1D(128,3,strides=1,padding='same')(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.2)(x)

        x = UpSampling1D(size=2)(x)

        x = Conv1D(64, 3, strides=1, padding='same')(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.2)(x)

        x = Conv1D(1, 3, strides=1, padding='same',activation='tanh')(x)
        x = Reshape((1,512, 1))(x)
        x = clip_layer()(x)
        x = mean_zero_layer()(x)

        x = Reshape((231,1))(x)

        generator_output = x

        generator = Model(inputs=[generator_input,label], outputs=generator_output, name='Generator')
        #model = Model(inputs=[generator_input,label], outputs=generator_output)
        generator.summary()
        return generator

    def discriminator(self, phaseshuffle_samples):


        discriminator_input = Input(shape=(231, 1), name='discriminator_input')

       

        x = discriminator_input
        x = GaussianNoise(0.05, input_shape=(231, 1))(x)

        x = Conv1D(1, 16, strides=1, padding='same',input_shape=(231, 1))(x)
        x = BatchNormalization()(x)
        x = LeakyReLU()(x)
        x = Dropout(0.5)(x)

        x = Conv1D(16, 32, strides=1, padding='same')(x)
        x = BatchNormalization()(x)
        x = LeakyReLU()(x)
        x = Dropout(0.5)(x)

        x = Conv1D(32, 64, strides=1, padding='same')(x)
        x = BatchNormalization()(x)
        x = LeakyReLU()(x)
        x = Dropout(0.5)(x)

        x = Conv1D(64, 128, strides=1, padding='same')(x)
        x = BatchNormalization()(x)
        x = LeakyReLU()(x)
        x = Dropout(0.5)(x)
        x = Flatten()(x)
        # x = Dense(1, kernel_regularizer=regularizers.l2(0.01),

        #                    activity_regularizer=regularizers.l1(0.01))(x)

        validity = Dense(1, kernel_initializer='he_normal')(x)
        label = Dense(2, kernel_initializer='he_normal', activation="softmax")(x)

        discriminator = Model(inputs=discriminator_input,outputs= [validity,label ], name='Discriminator')
       # model = Model(inputs=[discriminator_input,label], outputs=discriminator_output)
        discriminator.summary()
        return discriminator

    def train(self, epochs, batch_size=128, sample_interval=2, ap=0.1):


        x_plot_loss_g = []
        y_plot_loss_g = []

        if not os.path.exists('c-wgan231-3R-1-3'):
            os.makedirs('c-wgan231-3R-1-3/')



        for epoch in range(epochs):
            idx = np.random.randint(0, x.shape[0], batch_size)
            real_images = x[idx]
            d_steps = 5


           # dummy = np.zeros((batch_size, 1))

            for i in range(d_steps):


                random_latent_vectors = tf.random.normal( shape=(batch_size, self.latent_dim))

                with tf.GradientTape() as tape:
                    sampled_labels = np.random.randint(0, 2, (batch_size, 1))
                    fake_images = self.generator([random_latent_vectors,sampled_labels], training=True)
                    fake_logits,label1 = self.discriminator(fake_images,training=True)
                    # Get the logits for real images
                    real_logits,label2 = self.discriminator(real_images,training=True)
                    # Calculate discriminator loss using fake and real logits
                    d_cost = self.d_loss_fn(real_img=real_logits, fake_img=fake_logits)
                    label_loss = tf.reduce_mean(sparse_categorical_crossentropy(y_true=sampled_labels,y_pred=label1))
                    # Calculate the gradient penalty
                    # WS= wasserstein_distance(real_images, fake_images)
                    # d_cost1=np.abs(d_cost)
                    # log=math.log( d_cost1)
                    gp = self.gradient_penalty(batch_size, real_images, fake_images)

                    # Add the gradient penalty to the original discriminator loss
                    d_loss = 0.5*d_cost +0.5*label_loss+ gp * self.gp_weight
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

                generated_images = self.generator([random_latent_vectors,sampled_labels], training=True)

                b = generated_images.numpy()

                sio.savemat('c-wgan231-3R-1-3/%d.mat' % (epoch), {'eeg': b})
                # Get the discriminator logits for fake images
                gen_img_logits,label1 = self.discriminator(generated_images, training=True)
                # Calculate the generator loss

                # 频谱
                x1 = real_images[:, :, 0]
                x2 = generated_images[:, :, 0]
                Y = self.compute_fft(x1, num_fft=256)
                # Y = tf.convert_to_tensor(Y)
                Y2 = self.compute_fft(x2, num_fft=256)
               # Y2 = tf.Variable(Y2)
                SR = self.calculate_loss_bc(Y, Y2)
                lambda_sr = 1e-6
                # CR
                generated_images1 = generated_images[:, :, 0]
               # generated_images1 = tf.squeeze(generated_images, axis=2)
                table = np.array(generated_images1)
                y = np.array([np.sum(table[:, i]) / 128 for i in range(231)])
                xq = np.arange(231)
                C = self.compute_kappa(xq, y)
               # C = tf.Variable(C, dtype=tf.float32, trainable=True)
                # Preprocess real images
                real_images1 = real_images[:, :, 0]
              #  real_images1 = tf.squeeze(real_images, axis=2)
                table1 = np.array(real_images1)
                y1 = np.array([np.sum(table1[:, i]) / 128 for i in range(231)])
                xq1 = np.arange(231)
                C1 = self.compute_kappa(xq1, y1)
                CR = self.calculate_loss_bc(C, C1)
                lambda_cr = 1e-5
                # 反陷入
                z1 = tf.random.normal(shape=(batch_size, self.latent_dim))
                z2 = tf.random.normal(shape=(batch_size, self.latent_dim))

                s1 = self.generator([z1,sampled_labels], training=True)
                s2 = self.generator([z2,sampled_labels], training=True)
                s1 = tf.squeeze(s1, axis=2)
                s2 = tf.squeeze(s2, axis=2)
                epsilon = 1e-10
                norm_s1 = tf.maximum(tf.norm(s1, axis=1, keepdims=True), epsilon)
                norm_s2 = tf.maximum(tf.norm(s2, axis=1, keepdims=True), epsilon)
                s1 = s1 / norm_s1
                s2 = s2 / norm_s2
                AR = self.anti_collapse_regularizer(z1, z2, s1, s2)
                lambda_ar = 1e-3

                # loss_freq = wasserstein_distance(Y.detach(), Y2.detach())

                # loss_freq = loss_freq .numpy()
                # print(loss_freq)
                #########################################
                g_loss = self.g_loss_fn(gen_img_logits)


                a1 = 0.2
                b1 = 1 - a1
                # print(wd)
                # g_loss = g_loss + 1 / anti_collapse_regularizer * lambda_freq2
                # g_loss = g_loss + a*lambda_freq*loss_freq+b*(lambda_freq1*loss_freq3+(1 / anti_collapse_regularizer* lambda_freq2))
                # g_loss = g_loss + a1*lambda_freq * loss_freq + b1*(1 / anti_collapse_regularizer)
                g_loss = g_loss + a1 * (1 / AR * lambda_ar) + b1 * (
                            0.5 * lambda_sr * SR + 0.5 * lambda_cr * CR)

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
            sio.savemat('c-wgan231-3R-1-3/loss.mat', {'d_loss': x_plot_loss_g, 'g_loss': y_plot_loss_g})
            # print(errors[-1])
            '''
            if epoch < 4000:
                x_plot_loss_g.append(epoch)
                y_plot_loss_g.append(g_loss)             
                g_loss = 0
                x_plot_loss_d.append(epoch)
                y_plot_loss_d.append(d_loss)
                d_loss = 0
                plt.figure()
                plt.subplot(2, 1, 1)
                loss_plt_d = plt.plot(x_plot_loss_d, y_plot_loss_d, 'b-')
                plt.title('d_loss')
                plt.subplot(2, 1, 2)
                loss_plt_g = plt.plot(x_plot_loss_g, y_plot_loss_g, 'r-')
                plt.title('g_loss')
                plt.savefig('loss_wavegan-sin-1.png')
                sio.savemat('wavegan231-3R-lt2/loss.mat', {'d_loss': y_plot_loss_d, 'g_loss': y_plot_loss_g})
            '''


if __name__ == '__main__':
    gan = GAN()
    # 打印 Generator 参数量
    print("\nGenerator Summary:")
    gan.generator.summary()
    gen_params = gan.generator.count_params()
    print("Generator total parameters: {gen_params}",gen_params)

    # 打印 Discriminator 参数量
    print("\nDiscriminator Summary:")
    gan.discriminator.summary()
    disc_params = gan.discriminator.count_params()
    print("Discriminator total parameters: {disc_params}",disc_params)

    total_params = gen_params + disc_params
    print("Total parameters (Generator + Discriminator): {total_params}",total_params)
    param_memory_MB = total_params * 4 / (1024 ** 2)
    print("param_memory_MB",param_memory_MB)
    # gan.train(epochs=500, batch_size=128)

K.clear_session()