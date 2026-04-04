from __future__ import print_function, division
import tensorflow as tf
from tensorflow.keras.layers import (Input, Dense, Reshape, Flatten, Dropout, BatchNormalization,
                                     LeakyReLU, Conv1D, UpSampling1D, Embedding, Multiply, GaussianNoise)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import sparse_categorical_crossentropy
import matplotlib.pyplot as plt
import scipy.io as sio
import sys
import os
import numpy as np
from sklearn import preprocessing
import time

# 全局配置
n_classes = 2
tf.random.set_seed(42)
np.random.seed(42)
tf.keras.backend.set_floatx('float32')  # 统一精度

# 数据加载与预处理
PATH = './modma/subs1-14_25-38_taskeeg_data_cut.mat'
if not os.path.exists(PATH):
    raise FileNotFoundError(f"数据文件不存在：{PATH}，请检查路径")

data = sio.loadmat(PATH)
train_data = data['data'][:4000, :, :]
print("原始train_data形状:", train_data.shape)

# 维度调整：样本数×长度×通道数
train_data = train_data.swapaxes(1, 2)
all_data = np.zeros((4000, 250, 128), dtype=np.float32)

# 逐通道归一化
for i in range(128):
    channel_data = train_data[:, :, i:i + 1].squeeze(axis=2)
    scaler = preprocessing.MaxAbsScaler()
    normalized_data = scaler.fit_transform(channel_data)
    all_data[:, :, i:i + 1] = normalized_data[:, :, np.newaxis]

# 最终训练数据
X_train = all_data.reshape(4000, 250, 128).astype(np.float32)
x = X_train
print("预处理后数据形状:", x.shape)


class CWGANGP:
    def __init__(self):
        # 数据维度（显式定义，避免歧义）
        self.eeg_length = 250
        self.eeg_channels = 128
        self.eeg_shape = (self.eeg_length, self.eeg_channels)
        self.latent_dim = 250
        self.batch_size = 128
        self.gp_weight = 4.0

        # 优化器
        self.d_optimizer = Adam(learning_rate=0.0004, beta_1=0.5, beta_2=0.9)
        self.g_optimizer = Adam(learning_rate=0.0004, beta_1=0.5, beta_2=0.9)

        # 构建模型
        self.generator = self.build_generator()
        self.discriminator = self.build_discriminator()

        # 损失函数
        self.d_loss_fn = self.discriminator_loss
        self.g_loss_fn = self.generator_loss

    def discriminator_loss(self, real_logits, fake_logits):
        """WGAN判别器损失"""
        real_loss = tf.reduce_mean(real_logits)
        fake_loss = tf.reduce_mean(fake_logits)
        return fake_loss - real_loss

    def generator_loss(self, fake_logits):
        """WGAN生成器损失"""
        return -tf.reduce_mean(fake_logits)

    def gradient_penalty(self, real_images, fake_images):
        """WGAN-GP梯度惩罚"""
        batch_size = tf.shape(real_images)[0]
        alpha = tf.random.normal([batch_size, 1, 1], 0.0, 1.0)
        diff = fake_images - real_images
        interpolated = real_images + alpha * diff

        with tf.GradientTape() as gp_tape:
            gp_tape.watch(interpolated)
            pred, _ = self.discriminator(interpolated, training=True)

        grads = gp_tape.gradient(pred, [interpolated])[0]
        norm = tf.sqrt(tf.reduce_sum(tf.square(grads), axis=[1, 2]) + 1e-8)
        gp = tf.reduce_mean((norm - 1.0) ** 2)
        return gp

    def build_generator(self):
        """构建生成器（修复维度问题）"""
        # 输入：噪声 + 标签
        noise_input = Input(shape=(self.latent_dim,), name='generator_noise')
        label_input = Input(shape=(1,), dtype='int32', name='generator_label')

        # 标签嵌入（显式指定维度）
        label_embedding = Embedding(
            input_dim=n_classes,
            output_dim=self.latent_dim,
            embeddings_initializer='he_normal'
        )(label_input)
        label_embedding = Flatten()(label_embedding)
        x = Multiply()([noise_input, label_embedding])

        # 全连接层（显式计算维度，避免乘法歧义）
        dense_units = self.eeg_length * 64  # 250*64=16000
        x = Dense(dense_units, kernel_initializer='he_normal')(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.2)(x)

        # 显式Reshape（使用预定义的长度，避免硬编码）
        x = Reshape((self.eeg_length, 64))(x)

        # 卷积层1：提升通道数到128
        x = Conv1D(
            filters=128,
            kernel_size=3,
            strides=1,
            padding='same',
            kernel_initializer='he_normal'
        )(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.2)(x)

        # 最终输出（强制匹配EEG通道数）
        output = Conv1D(
            filters=self.eeg_channels,  # 显式使用128
            kernel_size=3,
            strides=1,
            padding='same',
            activation='tanh',
            kernel_initializer='he_normal'
        )(x)

        # 验证输出形状
        model = Model(inputs=[noise_input, label_input], outputs=output, name='Generator')
        print("生成器输出形状:", model.output_shape)  # 应输出 (None, 250, 128)
        model.summary()
        return model

    def build_discriminator(self):
        """构建判别器（匹配生成器输出）"""
        input_layer = Input(shape=self.eeg_shape, name='discriminator_input')
        print("判别器输入形状:", input_layer.shape)  # 应输出 (None, 250, 128)

        # 输入层：高斯噪声增强鲁棒性
        x = GaussianNoise(0.05)(input_layer)

        # 卷积特征提取
        x = Conv1D(128, 16, strides=1, padding='same', kernel_initializer='he_normal')(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.2)(x)
        x = Dropout(0.5)(x)

        x = Conv1D(64, 8, strides=1, padding='same', kernel_initializer='he_normal')(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.2)(x)
        x = Dropout(0.5)(x)

        x = Conv1D(32, 4, strides=1, padding='same', kernel_initializer='he_normal')(x)
        x = BatchNormalization()(x)
        x = LeakyReLU(alpha=0.2)(x)
        x = Dropout(0.5)(x)

        # 特征展平
        x = Flatten()(x)

        # 输出1：真假判断（WGAN不需要sigmoid）
        validity_output = Dense(1, kernel_initializer='he_normal')(x)
        # 输出2：标签分类
        label_output = Dense(n_classes, kernel_initializer='he_normal', activation='softmax')(x)

        model = Model(inputs=input_layer, outputs=[validity_output, label_output], name='Discriminator')
        model.summary()
        return model

    def train(self, epochs, sample_interval=10):
        """训练模型（增加维度验证）"""
        # 创建保存目录
        save_dir = 'c-wgan250-modma'
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        # 损失记录
        d_loss_history = []
        g_loss_history = []

        for epoch in range(epochs):
            # ---------------------
            #  训练判别器（多轮训练）
            # ---------------------
            d_loss_total = 0
            for _ in range(5):  # 判别器训练轮数
                # 采样真实数据
                idx = np.random.randint(0, x.shape[0], self.batch_size)
                real_images = x[idx]
                assert real_images.shape == (self.batch_size, self.eeg_length, self.eeg_channels), \
                    f"真实数据维度错误：{real_images.shape}，预期{(self.batch_size, 250, 128)}"

                # 生成假数据
                noise = tf.random.normal(shape=(self.batch_size, self.latent_dim))
                sampled_labels = np.random.randint(0, n_classes, (self.batch_size, 1))
                fake_images = self.generator([noise, sampled_labels], training=True)
                assert fake_images.shape == (self.batch_size, self.eeg_length, self.eeg_channels), \
                    f"生成数据维度错误：{fake_images.shape}，预期{(self.batch_size, 250, 128)}"

                # 计算判别器损失
                with tf.GradientTape() as tape:
                    real_validity, real_label = self.discriminator(real_images, training=True)
                    fake_validity, fake_label = self.discriminator(fake_images, training=True)

                    # WGAN损失 + 标签分类损失 + 梯度惩罚
                    wgan_loss = self.d_loss_fn(real_validity, fake_validity)
                    label_loss = tf.reduce_mean(sparse_categorical_crossentropy(sampled_labels, fake_label))
                    gp = self.gradient_penalty(real_images, fake_images)
                    d_loss = 0.5 * wgan_loss + 0.5 * label_loss + gp * self.gp_weight

                # 更新判别器参数
                d_grads = tape.gradient(d_loss, self.discriminator.trainable_variables)
                self.d_optimizer.apply_gradients(zip(d_grads, self.discriminator.trainable_variables))
                d_loss_total += d_loss.numpy()

            # 平均判别器损失
            d_loss_avg = d_loss_total / 5

            # ---------------------
            #  训练生成器
            # ---------------------
            noise = tf.random.normal(shape=(self.batch_size, self.latent_dim))
            sampled_labels = np.random.randint(0, n_classes, (self.batch_size, 1))

            with tf.GradientTape() as tape:
                fake_images = self.generator([noise, sampled_labels], training=True)
                fake_validity, _ = self.discriminator(fake_images, training=False)  # 冻结判别器
                g_loss = self.g_loss_fn(fake_validity)

            # 更新生成器参数
            g_grads = tape.gradient(g_loss, self.generator.trainable_variables)
            # 过滤None梯度
            g_grads = [g if g is not None else tf.zeros_like(v)
                       for g, v in zip(g_grads, self.generator.trainable_variables)]
            self.g_optimizer.apply_gradients(zip(g_grads, self.generator.trainable_variables))

            # ---------------------
            #  记录与保存
            # ---------------------
            g_loss_val = g_loss.numpy()
            d_loss_history.append(d_loss_avg)
            g_loss_history.append(g_loss_val)

            # 打印日志
            print(f"Epoch: {epoch:04d} | D Loss: {d_loss_avg:.4f} | G Loss: {g_loss_val:.4f}")

            # 保存生成数据（验证维度）
            if epoch % sample_interval == 0:
                fake_data = fake_images.numpy()
                print(f"保存数据形状：{fake_data.shape}")  # 验证是否为 (128, 250, 128)
                sio.savemat(os.path.join(save_dir, f'epoch_{epoch}.mat'), {'eeg': fake_data})

        # 保存损失记录
        sio.savemat(os.path.join(save_dir, 'loss_history.mat'), {
            'd_loss': d_loss_history,
            'g_loss': g_loss_history
        })

        # 绘制损失曲线
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(d_loss_history, 'b-', label='Discriminator Loss')
        plt.title('Discriminator Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()

        plt.subplot(1, 2, 2)
        plt.plot(g_loss_history, 'r-', label='Generator Loss')
        plt.title('Generator Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'loss_curve.png'))
        plt.show()


if __name__ == '__main__':
    # 初始化并训练模型
    gan = CWGANGP()
    gan.train(epochs=500, sample_interval=20)

    # 清理显存
    tf.keras.backend.clear_session()