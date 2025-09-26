# dice_tf2.py
import tensorflow as tf

def dice(x, axis: int = -1, epsilon: float = 1e-9, name: str = 'dice'):
    """
    DICE activation for TF2.

    y = p * x + (1 - p) * alpha * x
    where p = sigmoid( (x - mean) / std )

    Args:
      x: input tensor [..., D] (기본적으로 마지막 차원을 채널로 사용)
      axis: 채널 차원 (기본 -1; 이 구현은 -1 사용을 권장)
      epsilon: 수치 안정성
      name: variable scope 이름

    Note:
      alpha의 길이(채널 수)는 정적으로 알아야 합니다 (x.shape[axis] != None).
    """
    x = tf.convert_to_tensor(x)

    # axis 정규화(+로 바꾸기) 및 채널 수 확보(정적이어야 변수 생성 가능)
    rank_static = x.shape.rank
    if rank_static is None and axis < 0:
        # 동적 랭크에서 음수축은 처리 불가 -> 마지막 축만 지원 권장
        axis_py = -1
    else:
        axis_py = axis if axis >= 0 else (rank_static + axis if rank_static is not None else -1)

    ch_dim = x.shape[axis_py]
    if ch_dim is None:
        raise ValueError(
            "DICE: feature dimension must be statically known; "
            "set the last dimension of `x` before calling dice()."
        )

    # alpha 파라미터 (채널별 가중치)
    with tf.compat.v1.variable_scope(name, reuse=tf.compat.v1.AUTO_REUSE):
        alpha = tf.compat.v1.get_variable(
            name='alpha',
            shape=[int(ch_dim)],
            dtype=x.dtype,
            initializer=tf.zeros_initializer()
        )

    # 축 계산(해당 채널 축을 제외한 모든 축으로 평균/분산)
    r = tf.rank(x)
    ax = tf.constant(axis, dtype=tf.int32)
    ax = tf.where(ax < 0, ax + r, ax)  # 음수축 보정
    all_axes = tf.range(r)
    red_axes = tf.concat([all_axes[:ax], all_axes[ax + 1:]], axis=0)

    mean = tf.reduce_mean(x, axis=red_axes, keepdims=True)
    var  = tf.reduce_mean(tf.square(x - mean), axis=red_axes, keepdims=True)
    std  = tf.sqrt(var + epsilon)

    x_norm = (x - mean) / (std + epsilon)
    p = tf.sigmoid(x_norm)

    # alpha를 브로드캐스트 형태로 리쉐이프 (모든 축 1, 채널 축만 D)
    if rank_static is not None:
        bshape = [1] * rank_static
        bshape[axis_py] = int(ch_dim)
        alpha_bc = tf.reshape(alpha, bshape)
    else:
        # 동적 랭크 대응
        dyn_shape = tf.shape(x)
        ones = tf.ones([r], dtype=dyn_shape.dtype)
        bshape = tf.cast(ones, tf.int32)
        # 해당 채널 축에만 실제 길이 대입
        ch_len = dyn_shape[ax]
        bshape = tf.tensor_scatter_nd_update(
            bshape, indices=tf.reshape(ax, [1, 1]), updates=tf.reshape(ch_len, [1])
        )
        alpha_bc = tf.reshape(alpha, bshape)

    y = p * x + (1.0 - p) * alpha_bc * x
    return y


def parametric_relu(x, name: str = 'prelu'):
    """
    PReLU for TF2: y = max(0, x) + a * min(0, x)
    a(shape=[C]) is trainable per-channel parameter over the last dimension.
    """
    x = tf.convert_to_tensor(x)
    ch_dim = x.shape[-1]
    if ch_dim is None:
        raise ValueError(
            "PReLU: last dimension (channels) must be statically known."
        )

    with tf.compat.v1.variable_scope(name, reuse=tf.compat.v1.AUTO_REUSE):
        alpha = tf.compat.v1.get_variable(
            name='alpha',
            shape=[int(ch_dim)],
            dtype=x.dtype,
            initializer=tf.zeros_initializer()
        )

    # 브로드캐스트: [C] -> [..., C]
    alpha_bc = tf.reshape(alpha, [1] * (x.shape.rank - 1) + [int(ch_dim)])

    pos = tf.nn.relu(x)
    neg = -tf.nn.relu(-x)  # min(0,x)
    return pos + alpha_bc * neg
