import argparse
import os
import torch


from ..data_provider.data_factory import data_provider
from ..exp.exp_long_term_forecasting import Exp_Long_Term_Forecast


def predict_csv(args, csv_file, checkpoint_path=None, save_path=None):
    """
    使用训练好的模型对任意CSV文件进行预测，并将预测结果逆归一化到原始数值空间
    """
    # ========== 1. 修改 args 为新 CSV ==========
    args.root_path = os.path.dirname(csv_file) + "/"   # CSV 所在文件夹
    args.data_path = os.path.basename(csv_file)        # CSV 文件名
    args.data = "custom"                               # 数据类型改为 custom

    # ========== 2. 初始化实验类 ==========
    exp = Exp_Long_Term_Forecast(args)

    # 构建数据（返回 dataset 和 dataloader）
    dataset, data_loader = data_provider(args, flag='test')

    # ========== 3. 加载模型 ==========
    if checkpoint_path is None:
        checkpoint_path = os.path.join(args.checkpoints, args.model_id, 'checkpoint.pth')
    print(f"Loading model from {checkpoint_path}")
    exp.model.load_state_dict(torch.load(checkpoint_path, map_location=exp.device))
    exp.model.eval()

    # ========== 4. 预测 ==========
    preds = []
    with torch.no_grad():
        for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(data_loader):
            batch_x = batch_x.float().to(exp.device)
            batch_y = batch_y.float().to(exp.device)
            batch_x_mark = batch_x_mark.float().to(exp.device)
            batch_y_mark = batch_y_mark.float().to(exp.device)

            # decoder input
            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
            dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(exp.device)

            outputs = exp.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, -args.pred_len:, f_dim:]
            outputs = outputs.detach().cpu().numpy()
            preds.append(outputs)

    preds = np.concatenate(preds, axis=0)

    # ========== 5. 逆归一化（关键修改） ==========
    try:
        scaler = dataset.scaler  # Dataset_Custom 里一般保存了 StandardScaler
        preds_restored = scaler.inverse_transform(preds.reshape(-1, preds.shape[-1]))
        preds_restored = preds_restored.reshape(preds.shape)
    except Exception as e:
        print("⚠️ 没有找到 scaler，直接返回标准化后的结果:", e)
        preds_restored = preds

    # ========== 6. 保存结果 ==========
    if save_path is not None:
        np.save(save_path, preds_restored)
        print(f"Predictions saved to {save_path}")

    return preds_restored

import pandas as pd

def save_preds_to_csv(preds, save_csv_path, save_1step_path=None):
    """
    将预测结果 preds (N, pred_len, C) 保存为一个 CSV 文件
    - N: 样本数
    - pred_len: 预测步长
    - C: 变量数
    """
    N, pred_len, C = preds.shape

    # 构造列名 (var1_step1, var1_step2, ..., varC_stepP)
    columns = [f"var{c+1}_step{s+1}" for c in range(C) for s in range(pred_len)]

    # reshape 成二维表 (N, pred_len * C)
    df_preds = pd.DataFrame(
        preds.reshape(N, pred_len * C),
        columns=columns
    )
    df_preds.to_csv(save_csv_path, index=False)
    print(f"预测结果已保存到 {save_csv_path}")

    # 保存未来 1 步预测结果（每个变量一列）
    if save_1step_path:
        df_one_step = pd.DataFrame(
            preds[:, 0, :],
            columns=[f"var{c+1}_step1" for c in range(C)]
        )
        df_one_step.to_csv(save_1step_path, index=False)
        print(f"未来 1 步预测结果已保存到 {save_1step_path}")

import pandas as pd
import numpy as np

def predict_csv(args, csv_file, checkpoint_path=None, save_npy_path=None):
    """
    使用训练好的模型对 CSV 数据进行预测。
    返回：
        preds: 预测数组，已尝试逆归一化
        dataset: 数据集对象（可用于读取 scaler 或列名）
    """
    # --- 调整 args 指向新 CSV ---
    args.root_path = os.path.dirname(csv_file)
    args.data_path = os.path.basename(csv_file)
    args.data = "custom"

    # --- 初始化实验类并构造数据集/loader ---
    exp = Exp_Long_Term_Forecast(args)
    dataset, data_loader = data_provider(args, flag='test')

    # --- 构造 checkpoint 路径 ---
    if checkpoint_path is None:
        checkpoint_path = os.path.normpath(os.path.join(args.checkpoints, args.model_id, 'checkpoint.pth'))
    print(f"[INFO] Loading model from: {checkpoint_path}")
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # --- 加载模型 ---
    exp.model.load_state_dict(torch.load(checkpoint_path, map_location=exp.device))
    exp.model.eval()

    # --- 预测 ---
    preds = []
    with torch.no_grad():
        for batch_x, batch_y, batch_x_mark, batch_y_mark in data_loader:
            batch_x = batch_x.float().to(exp.device)
            batch_y = batch_y.float().to(exp.device)
            batch_x_mark = batch_x_mark.float().to(exp.device)
            batch_y_mark = batch_y_mark.float().to(exp.device)

            dec_inp = torch.zeros_like(batch_y[:, -args.pred_len:, :]).float()
            dec_inp = torch.cat([batch_y[:, :args.label_len, :], dec_inp], dim=1).float().to(exp.device)

            outputs = exp.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)

            f_dim = -1 if args.features == 'MS' else 0
            outputs = outputs[:, -args.pred_len:, f_dim:].detach().cpu().numpy()
            preds.append(outputs)

    preds = np.concatenate(preds, axis=0)
    print(f"[INFO] Prediction completed, shape: {preds.shape}")

    # --- 尝试逆归一化 ---
    try:
        scaler = dataset.scaler
        preds_2d = preds.reshape(-1, preds.shape[-1])
        preds_inv_2d = scaler.inverse_transform(preds_2d)
        preds = preds_inv_2d.reshape(preds.shape)
        print("[INFO] Predictions have been inverse-transformed using scaler.")
    except Exception as e:
        print(f"[WARN] Inverse transform failed, returning normalized predictions. Error: {e}")

    # --- 保存预测文件 ---
    if save_npy_path:
        save_npy_path = os.path.normpath(save_npy_path)
        os.makedirs(os.path.dirname(save_npy_path), exist_ok=True)
        np.save(save_npy_path, preds)
        print(f"[INFO] Predictions saved to {save_npy_path}")

    return preds, dataset


def save_preds_aligned_move_last_to_pos(preds, original_csv, save_csv_path):
    """
    将 preds (N, pred_len, C) 中最后一个样本 preds[-1] 保存为 CSV。
    行表示时间（未来 pred_len 个日期），列按照 original_csv 的列顺序（去掉 'date'）排列。
    规则（按用户要求）：将预测结果的最后一列移动到“倒数第四列”的位置（即在非日期列上 insert_pos = C - 4），
    并把从该位置开始的原列向右平移一位。
    """
    N, pred_len, C = preds.shape

    # 读取原始 CSV 的列顺序
    # 读取原始 CSV
    df_raw = pd.read_csv(original_csv)

    # 确保 date 列解析正确
    if df_raw['date'].dtype == 'int64' or df_raw['date'].dtype == 'object':
        # 处理 YYYYMMDD 格式
        df_raw['date'] = pd.to_datetime(df_raw['date'].astype(str), format='%Y%m%d', errors='coerce')

    # 检查是否有 NaT
    if df_raw['date'].isna().any():
        raise ValueError("原始 CSV 中 date 列包含无法解析的值，请检查格式")

    value_cols = [c for c in df_raw.columns if c != 'date']  # 原始非日期列顺序
    if len(value_cols) != C:
        raise ValueError(f"预测变量数量 C={C} 与原始 CSV 的非日期列数量 {len(value_cols)} 不匹配。\n"
                         f"原始列名: {value_cols}")

    # 只取最后一个样本（最后一个时间点），这是你要求的“最后一个时间节点的所有预测结果”
    final_preds = preds[-1]  # (pred_len, C)

    # 计算插入位置（对于非日期列）
    # 用户要求移动到“倒数第四列”：insert_pos = C - 4
    if C >= 4:
        insert_pos = C - 4
        # 构建每个预测列（pred index -> 原始列名）的映射
        # 对于 pred index j (0..C-2): 如果 j < insert_pos -> k=j else k=j+1
        col_names_for_preds = [None] * C
        for j in range(C - 1):
            if j < insert_pos:
                k = j
            else:
                k = j + 1
            col_names_for_preds[j] = value_cols[k]
        # 最后一个预测列放到 insert_pos
        col_names_for_preds[C - 1] = value_cols[insert_pos]
        # col_names_for_preds 长度为 C，且表示 final_preds 中每列对应的目标列名
    else:
        # C < 4 时我们不做特殊移动（保持原顺序）
        col_names_for_preds = value_cols.copy()

    # 将 final_preds（按预测列顺序）赋予 col_names_for_preds，然后再重排为 value_cols 顺序保存
    df_pred = pd.DataFrame(final_preds, columns=col_names_for_preds)
    # 按原始列顺序 value_cols 排序（这样列名一致，但数据已按映射放到正确位置）
    df_pred = df_pred[value_cols]

    # 推断时间频率并生成未来日期（从原始最后一个日期开始向后推）
    df_raw['date'] = pd.to_datetime(df_raw['date'])
    inferred_freq = pd.infer_freq(df_raw['date'])
    if inferred_freq is None:
        inferred_freq = 'D'

    last_date = df_raw['date'].max()
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=pred_len, freq=inferred_freq)

    # 根据原始日期是否包含时间部分决定格式
    has_time = (df_raw['date'].dt.floor('D') != df_raw['date']).any()
    date_fmt = "%Y-%m-%d %H:%M:%S" if has_time else "%Y-%m-%d"
    df_pred.insert(0, 'date', [d.strftime(date_fmt) for d in future_dates])

    # 保存
    os.makedirs(os.path.dirname(save_csv_path) or ".", exist_ok=True)
    df_pred.to_csv(save_csv_path, index=False)
    print(f"✅ 预测结果（最后一个时间点）已按原始列顺序保存到: {save_csv_path}")



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='LightTS')

    # basic config
    parser.add_argument('--task_name', type=str, required=False, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection]')
    parser.add_argument('--is_training', type=int, required=False, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=False, default='test', help='model id')
    parser.add_argument('--model', type=str, required=False, default='TimesNet',
                        help='model name, options: [Autoformer, Transformer, TimesNet]')

    # data loader
    parser.add_argument('--data', type=str, required=False, default='custom', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./dataset/stock/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='sh600036.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='close', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=24, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=12, help='start token length')
    parser.add_argument('--pred_len', type=int, default=24, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # inputation task
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio')

    # anomaly detection task
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio (%%)')

    # model define
    parser.add_argument('--expand', type=int, default=2, help='expansion factor for Mamba')
    parser.add_argument('--d_conv', type=int, default=4, help='conv kernel size for Mamba')
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=128, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=1024, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='down sampling method, only support avg, max, conv')
    parser.add_argument('--seg_len', type=int, default=96,
                        help='the length of segmen-wise iteration of SegRNN')

    # optimization
    parser.add_argument('--num_workers', type=int, default=0, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--gpu_type', type=str, default='cuda', help='gpu type')  # cuda or mps
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # metrics (dtw)
    parser.add_argument('--use_dtw', type=bool, default=False,
                        help='the controller of using dtw metric (dtw is time consuming, not suggested unless necessary)')

    # Augmentation
    parser.add_argument('--augmentation_ratio', type=int, default=0, help="How many times to augment")
    parser.add_argument('--seed', type=int, default=2, help="Randomization seed")
    parser.add_argument('--jitter', default=False, action="store_true", help="Jitter preset augmentation")
    parser.add_argument('--scaling', default=False, action="store_true", help="Scaling preset augmentation")
    parser.add_argument('--permutation', default=False, action="store_true",
                        help="Equal Length Permutation preset augmentation")
    parser.add_argument('--randompermutation', default=False, action="store_true",
                        help="Random Length Permutation preset augmentation")
    parser.add_argument('--magwarp', default=False, action="store_true", help="Magnitude warp preset augmentation")
    parser.add_argument('--timewarp', default=False, action="store_true", help="Time warp preset augmentation")
    parser.add_argument('--windowslice', default=False, action="store_true", help="Window slice preset augmentation")
    parser.add_argument('--windowwarp', default=False, action="store_true", help="Window warp preset augmentation")
    parser.add_argument('--rotation', default=False, action="store_true", help="Rotation preset augmentation")
    parser.add_argument('--spawner', default=False, action="store_true", help="SPAWNER preset augmentation")
    parser.add_argument('--dtwwarp', default=False, action="store_true", help="DTW warp preset augmentation")
    parser.add_argument('--shapedtwwarp', default=False, action="store_true", help="Shape DTW warp preset augmentation")
    parser.add_argument('--wdba', default=False, action="store_true", help="Weighted DBA preset augmentation")
    parser.add_argument('--discdtw', default=False, action="store_true",
                        help="Discrimitive DTW warp preset augmentation")
    parser.add_argument('--discsdtw', default=False, action="store_true",
                        help="Discrimitive shapeDTW warp preset augmentation")
    parser.add_argument('--extra_tag', type=str, default="", help="Anything extra")

    # TimeXer
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')

    args = parser.parse_args()

    # ========== 调用预测函数 ==========
    # csv_file = "./dataset/stock/sh600276.csv"  # 换成你的CSV
    # preds = predict_csv(
    #     args,
    #     csv_file,
    #     checkpoint_path="./checkpoints/long_term_forecast_test_TimesNet_custom_ftM_sl24_ll12_pl12_dm64_nh8_el2_dl1_df512_expand2_dc4_fc1_ebtimeF_dtTrue_test_0/checkpoint.pth",
    #     save_path="./results/stock_preds.npy"
    # )
    #
    # print("预测完成，结果维度:", preds.shape)
    #
    #
    # # 保存预测结果 (自动适配 pred_len 和变量数)
    # save_preds_to_csv(preds,
    #                   "./results/stock_preds.csv",
    #                   "./results/stock_preds_1step.csv")

    # 调用预测案例

    app_dir = os.path.dirname(os.path.abspath(__file__))
    csv_file = os.path.join(app_dir, "..\\dataset\\stock\\sh600276.csv")
    checkpoint = os.path.join(app_dir, "..\\checkpoints\\TimesNet\\checkpoint.pth")
    save_npy = os.path.join(app_dir, "..\\results\\stock_preds.npy")
    save_csv = os.path.join(app_dir, "..\\results\\stock_preds_aligned.csv")

    preds, dataset = predict_csv(args, csv_file, checkpoint_path=checkpoint, save_npy_path=save_npy)
    # 将最后一个时间点（preds[-1]）按规则保存到 CSV
    save_preds_aligned_move_last_to_pos(preds, csv_file, save_csv)