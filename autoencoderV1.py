from pathlib import Path
from optuna.trial import TrialState
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

import numpy as np
import pandas as pd
import torch.nn as nn
import matplotlib as mlp
import matplotlib.pyplot as plt

import optuna
import torch
import ast
import os
"""
VARIABLES DE FUNCIONAMIENTO
"""
direccion_base_datos = Path("./aligned_QPSK_database")
nombre_experimento = "qpsk_0.5%_0km_14p86SNR_68axneurons_4latent"
tipo_datos = "QPSK" #QPSK, 16QAM

"""
VARIABLES DE ENTRENAMIENTO
"""
folds_cross_validation = 10
porcentaje_pool_entrenamiento_escenario = 0.005
batch_size = 500 #aumentar segun memoria disponible
learning_rate = 1e-2

"""
16QAM
"""
lista_OSNR_entrenamiento_16QAM = ["35"]
lista_espaciamiento_entrenamiento_16QAM = ["15"] #["15", "15p5", "16","16p5", "17", "17p6", "18", "50"]

"""
QPSK
"""
lista_distancia_entrenamiento_QPSK = ["0"]
lista_SNR_entrenamiento_QPSK = ["14p86"]
"""
lista_SNR_entrenamiento_QPSK = ["3p38", "3p53", "3p55", "3p60", "3p61", "3p62", "3p64", "3p71", "3p72", "3p73", "5p50", "5p57", "5p59", "5p62", "5p68", "5p69", "5p70", "5p71", "5p74", "5p75", "7p92", "7p95", "8p00", "8p08", "8p10", "8p11", "8p13", "8p14", "8p17", "8p20", "11p24", "11p27", "11p28", "11p29", "11p32", "11p35", "11p37", "11p39", "11p44", "11p50", "12p93", "13p01", "13p07", "13p09", "13p16", "13p17", "13p18", "13p29", "13p33", "13p34", "14p52", "14p53", "14p54", "14p56", "14p61", "14p62", "14p63", "14p64", "14p82", "14p86"]
"""
"""
VARIABLES DE PARAMETRIZACION
"""
parametrization_trials = 100 #cantidad maxima de intentos
parametrization_time = 129600 #tiempo limite
latent_features = 4
max_features = 68

"""
CONSTANTES DE FUNCIONAMIENTO
"""

QPSK_CONSTELLATION = np.array([
    0.707 + 0.707j,   # 00
   -0.707 + 0.707j,   # 01
   -0.707 - 0.707j,   # 10
    0.707 - 0.707j    # 11
])

QAM16_CONSTELLATION = np.array([
    -3 + 3j,  # 0000
    -3 + 1j,  # 0001
    -3 - 3j,  # 0010
    -3 - 1j,  # 0011
    -1 + 3j,  # 0100
    -1 + 1j,  # 0101
    -1 - 3j,  # 0110
    -1 - 1j,  # 0111
    +3 + 3j,  # 1000
    +3 + 1j,  # 1001
    +3 - 3j,  # 1010
    +3 - 1j,  # 1011
    +1 + 3j,  # 1100
    +1 + 1j,  # 1101
    +1 - 3j,  # 1110
    +1 - 1j  # 1111
])

"""
FUNCIONES
"""

def dataloader16QAM(PATH: str, SPACING: str, OSNR: str) -> tuple[np.array, np.array]:
    """
    Loads the data to be used, only loads the relevant data.

    It searches the data base parsing the names of the directorys until it finds the one whose "GHz" matches with the
    spacing, after that it serarches that directory parcing the names of the files until it finds the one whose "db"
    matches with the OSNR then it loads the file and returns the data.

    Parameters:
        PATH (string): the relative path to the database.
        SPACING (string): the user defined spacing.
        OSNR (string): The user defined osnr.
    Returns:
        rx (np.ndarray): the I and Q coordinates as imaginary numbers.
        tx (np.ndarray): the I and Q coordinates imaginary numbers.
    """
    DB_Path = Path(PATH)
    for directory in sorted(DB_Path.iterdir()):
        if directory.is_file() or directory.name[-3:] != "GHz":
            if directory.name == "single_ch":
                dir_name = "50GHz"
            elif directory.name == "2x16QAM_16GBd.csv":
                tx_matix = pd.read_csv(directory)
                tx = tx_matix["I"].to_numpy() + 1j * tx_matix["Q"].to_numpy()
                continue
            else:
                continue
        else:
            dir_name = directory.name
        if SPACING == str(dir_name[0:dir_name.find("GHz")]):
            for subdir in sorted(directory.iterdir()):
                if subdir.is_dir():
                    continue
                if subdir.name[subdir.name.find("consY")+len("consY"):subdir.name.find("dB")] == OSNR:
                    rx_matrix = pd.read_csv(subdir)
                    rx = rx_matrix["I"].to_numpy() + 1j * rx_matrix["Q"].to_numpy()
    return rx, tx

def dataloaderqps(PATH: str, DISTANCE: int, SNR: str) -> tuple[np.array, np.array]:
    """
    Loads the data to be used, only loads the relevant data.

    It searches the data base parsing the names of the directorys until it finds the one whose "GHz" matches with the
    spacing, after that it serarches that directory parcing the names of the files until it finds the one whose "db"
    matches with the OSNR then it loads the file and returns the data.

    Parameters:
        PATH (string): the relative path to the database.
        DISTANCE (int): the user defined distance.
        SNR (string): The user defined snr.
    Returns:
        rx (np.ndarray): the I and Q coordinates of the recived simbols as complex numbers.
        tx (np.ndarray): the I and Q coordinates of the transmited simbols as complex numbers.
    """

    DB_Path = Path(PATH)
    for directory in sorted(DB_Path.iterdir()):
        if directory.is_file():
            continue
        elif str(DISTANCE) == directory.name[:-2]:
            for subdir in sorted(directory.iterdir()):
                if subdir.name[subdir.name.find("_snr")+len("_snr"):subdir.name.find("dB.")] == str(SNR):
                    matrix = pd.read_csv(subdir)
                    tx = np.array(matrix["tx"])
                    rx = np.array(matrix["rx"])
                    tx = [complex(s) for s in tx]
                    rx = [complex(s) for s in rx]
    return rx, tx

def sync_signals(tx, rx):
    """
    Sincroniza correlacionando componentes I y Q de forma independiente.
    """
    eps = 1e-9

    # Normalización
    def normalize_signal(s):
        # Separamos componentes para normalizar desvíos de DC y escala de forma independiente
        components = [s.real, s.imag]
        norm_comp = [(c - np.mean(c)) / (np.std(c) + eps) for c in components]
        return norm_comp

    tx_i, tx_q = normalize_signal(tx)
    rx_i, rx_q = normalize_signal(rx)

    # Correlaciones cruzadas (II y QQ)
    corr_ii = np.correlate(rx_i, tx_i, mode="full")
    corr_qq = np.correlate(rx_q, tx_q, mode="full")

    # Suma y detección de retardo (delay)
    total_corr = corr_ii + corr_qq
    delay = np.argmax(total_corr) - (len(tx) - 1)

    # Recorte y alineación
    if delay < 0:
        # El receptor empezó después que el transmisor (o hay pérdida inicial)
        rx_sync = rx[: len(tx) + delay]
        tx_sync = tx[-delay : -delay + len(rx_sync)]
    else:
        # El receptor tiene un retraso positivo
        rx_sync = rx[delay : delay + len(tx)]
        tx_sync = tx[: len(rx_sync)]

    return tx_sync, rx_sync, delay, corr_ii, corr_qq

def demodulate(signal, constellation):
    """
    Demodula buscando el símbolo más cercano (Hard Decision).
    """
    M = len(constellation)
    k = int(np.log2(M))

    # 1. Encontrar el índice del símbolo más cercano en la constelación para cada punto
    distances = np.abs(signal[:, None] - constellation[None, :])
    sym_indices = np.argmin(distances, axis=1)

    # 2. Convertir índices decimales de vuelta a bits
    # Creamos una matriz donde cada fila es la representación binaria del índice
    # Ejemplo para k=2: 0->[0,0], 1->[0,1], 2->[1,0], 3->[1,1]
    bit_map = np.array([[int(b) for b in format(i, f'0{k}b')] for i in range(M)])

    # Extraemos los bits correspondientes a los índices detectados
    bits = bit_map[sym_indices].flatten()

    return bits

mse_loss = nn.MSELoss()
ce_loss  = nn.CrossEntropyLoss()
def hybrid_loss(s_out, target_iq, alpha=0.7):

    # MSE
    loss_mse = mse_loss(s_out, target_iq)
    # Cross Entropy
    loss_ce = ce_loss(s_out, target_iq)

    return alpha * loss_mse + (1 - alpha) * loss_ce

def objective(trial):

    DEVICE = torch.device("cpu")
    model = define_model(trial).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    EPOCHS = 50  # suficiente para búsqueda

    for epoch in range(EPOCHS):

        model.train()
        for batch_features, batch_targets in train_loader:

            batch_features = batch_features.to(DEVICE)
            batch_targets = batch_targets.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(batch_features)

            loss = hybrid_loss(
            outputs,
            batch_targets
            )

            loss.backward()
            optimizer.step()

        # VALIDACIÓN
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for batch_features, batch_targets in test_loader:

                batch_features = batch_features.to(DEVICE)
                batch_targets = batch_targets.to(DEVICE)

                outputs = model(batch_features)

                loss = hybrid_loss(
                outputs,
                batch_targets
                )

                val_loss += loss.item() * batch_features.size(0)

        val_loss /= len(test_loader.dataset)

        # optional pruning
        trial.report(val_loss, epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return val_loss

def define_model(trial):

    n_layers = trial.suggest_int("n_layers", 1, 3)
    encoder_layers = []
    encoder_sizes = []
    in_features = 2
    out_features = max_features

    # -EnCoDEr
    for i in range(n_layers):
        out_features = trial.suggest_int(f"n_units_l{i}", 4, out_features, step=16)
        encoder_layers.append(nn.Linear(in_features, out_features))
        encoder_layers.append(nn.ReLU())
        encoder_sizes.append(out_features)
        in_features = out_features

    # -latSpace
    if out_features > latent_features:
        out_features = 4
    latent_dim = trial.suggest_int("latent_dim", 2, out_features)
    encoder_layers.append(nn.Linear(in_features, latent_dim))

    # -DeCoDeR
    decoder_layers = []
    in_features = latent_dim

    for out_features in reversed(encoder_sizes):
        decoder_layers.append(nn.Linear(in_features, out_features))
        decoder_layers.append(nn.ReLU())
        in_features = out_features

    # salida reconstrucción I,Q
    decoder_layers.append(nn.Linear(in_features, 2))

    model = nn.Sequential(*(encoder_layers + decoder_layers))

    return model

def repeate_model(trial):

    n_layers = trial.params["n_layers"]
    encoder_layers = []
    encoder_sizes = []
    in_features = 2

    # -EnCoDEr
    for i in range(n_layers):
        out_features = trial.params[f"n_units_l{i}"]
        encoder_layers.append(nn.Linear(in_features, out_features))
        encoder_layers.append(nn.ReLU())
        encoder_sizes.append(out_features)
        in_features = out_features

    latent_dim = trial.params["latent_dim"]
    encoder_layers.append(nn.Linear(in_features, latent_dim))

    # -DeCoDeR
    decoder_layers = []
    in_features = latent_dim

    for out_features in reversed(encoder_sizes):
        decoder_layers.append(nn.Linear(in_features, out_features))
        decoder_layers.append(nn.ReLU())
        in_features = out_features

    decoder_layers.append(nn.Linear(in_features, 2))

    model = nn.Sequential(*(encoder_layers + decoder_layers))

    return model

"""
CLASES
"""
class QAMDataset(Dataset):
    def __init__(self, features, targets):
        self.features = features
        self.targets = targets

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        return self.features[idx], self.targets[idx]


"""
ALGORITMO PRINCIPAL
"""
"""
LECTURA DE DATOS DE ENTRENAMIENTO
"""
print("Leyendo datos")

if tipo_datos == "QPSK":
    carpetas_entrenamiento = lista_distancia_entrenamiento_QPSK
    archivos_entrenamiento = lista_SNR_entrenamiento_QPSK
else:
    carpetas_entrenamiento = lista_espaciamiento_entrenamiento_16QAM
    archivos_entrenamiento = lista_OSNR_entrenamiento_16QAM

X_test = np.empty([0,2])
Y_test = np.empty([0,2])
X_train = np.empty([0,2])
Y_train = np.empty([0,2])

for spacing in carpetas_entrenamiento:
    print(spacing)
    for OSNR in archivos_entrenamiento:
        print(" "+OSNR)
        if spacing == "50" and tipo_datos == "16QAM":
            OSNR = str(float(OSNR)-3.7)

        """
        16QAM
        """
        if tipo_datos == "16QAM":
            rx, tx = dataloader16QAM(direccion_base_datos, spacing, OSNR)

            """
            SINCRONIZACION DE DATOS
            """
            print("sincronizando datos")

            rotation_results = []
            for rot in [1, 1j, -1, -1j]:
                rx_rotated = rx * rot

                # Sincronización y alineación
                tx_s, rx_s, delay, _, _ = sync_signals(tx, rx_rotated)

                # Demodulación y cálculo de BER
                b_ref = demodulate(tx_s, QAM16_CONSTELLATION)
                b_rx  = demodulate(rx_s, QAM16_CONSTELLATION)

                n = min(len(b_ref), len(b_rx))
                if n == 0: continue

                ber = np.mean(b_ref[:n] != b_rx[:n])
                rotation_results.append({'ber': ber, 'delay': delay, 'rot':rot})

            if rotation_results:
                best_case = min(rotation_results, key=lambda x: x['ber'])

                if best_case['delay'] < 0:
                    # El receptor empezó después que el transmisor (o hay pérdida inicial)
                    rx_sync = (rx*best_case['rot'])[: len(tx) + best_case['delay']]
                    tx_sync = tx[-best_case['delay'] : -best_case['delay'] + len(rx_sync)]
                else:
                    # El receptor tiene un retraso positivo
                    rx_sync = (rx*best_case['rot'])[best_case['delay'] : best_case['delay'] + len(tx)]
                    tx_sync = tx[: len(rx_sync)]

            """
            QPSK
            """
        else:
            rx_sync, tx_sync = dataloaderqps(direccion_base_datos, spacing, OSNR)

        """
        ALEATORIZACION Y ELECCION DATOS ENTRENAMIENTO
        """
        print("preparando datos de entrenamiento")
        X = np.array([[z.real, z.imag] for z in tx_sync])
        Y = np.array([[z.real, z.imag] for z in rx_sync])

        X_train_incomplete, X_test_incomplete, Y_train_incomplete, Y_test_incomplete = train_test_split(X, Y, train_size = porcentaje_pool_entrenamiento_escenario, shuffle = True)

        os.makedirs(f"./resultados/datos/{nombre_experimento}/{spacing}", exist_ok=True)

        data_filtrada = pd.DataFrame()
        data_filtrada["tx_test"] = pd.Series(X_test_incomplete.tolist(), dtype='object')
        data_filtrada["rx_test"] = pd.Series(Y_test_incomplete.tolist(), dtype='object')
        data_filtrada["tx_train"] = pd.Series(X_train_incomplete.tolist(), dtype='object')
        data_filtrada["rx_train"] = pd.Series(Y_train_incomplete.tolist(), dtype='object')

        data_filtrada.to_csv(f"./resultados/datos/{nombre_experimento}/{spacing}/{OSNR}.csv", index=False)

        X_test = np.append(X_test, X_test_incomplete, axis = 0)
        Y_test = np.append(Y_test, Y_test_incomplete, axis = 0)
        X_train = np.append(X_train, X_train_incomplete, axis = 0)
        Y_train = np.append(Y_train, Y_train_incomplete, axis = 0)

X_test = np.array_split(X_test, folds_cross_validation)
Y_test = np.array_split(Y_test, folds_cross_validation)
X_train = np.array_split(X_train, folds_cross_validation)
Y_train = np.array_split(Y_train, folds_cross_validation)

average_loss = 0
best_loss = 100
best_fold = 0
for i in range(len(X_train)):

    scaler = MinMaxScaler().fit(X_train[i])

    X_train_scaled = scaler.transform(X_train[i])
    X_test_scaled = scaler.transform(X_test[i])
    Y_train_scaled = scaler.transform(Y_train[i])
    Y_test_scaled = scaler.transform(Y_test[i])

    X_train_tensor = torch.FloatTensor(X_train_scaled)
    Y_train_tensor = torch.FloatTensor(Y_train_scaled)
    X_test_tensor = torch.FloatTensor(X_test_scaled)
    Y_test_tensor = torch.FloatTensor(Y_test_scaled)

    train_dataset = QAMDataset(X_train_tensor, Y_train_tensor)
    test_dataset  = QAMDataset(X_test_tensor,  Y_test_tensor)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    DEVICE = torch.device("cpu")
    file = Path(f"./resultados/modelos/{nombre_experimento}.pth")
    """
    PARAMETRIZACION DEL MODELO
    """
    print("parametrizando modelo")
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=parametrization_trials, timeout=parametrization_time)
    trial = study.best_trial
    model = repeate_model(trial).to(DEVICE)

    optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate
    )

    EPOCHS = 60
    for epoch in range(EPOCHS):

        model.train()
        train_loss = 0.0

        for batch_features, batch_targets in train_loader:

            batch_features = batch_features.to(DEVICE)
            batch_targets = batch_targets.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(batch_features)

            loss = hybrid_loss(
                outputs,
                batch_targets
            )

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * batch_features.size(0)

        train_loss /= len(train_loader.dataset)

        # VALIDACIÓN
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for batch_features, batch_targets in test_loader:

                batch_features = batch_features.to(DEVICE)
                batch_targets = batch_targets.to(DEVICE)

                outputs = model(batch_features)

                loss = hybrid_loss(
                outputs,
                batch_targets
                )

                val_loss += loss.item() * batch_features.size(0)

        val_loss /= len(test_loader.dataset)

    average_loss += val_loss
    if val_loss < best_loss:
        best_loss = val_loss
        best_case = i
        best_model = repeate_model(trial).to(DEVICE)
average_loss = average_loss/folds_cross_validation

"""
ENTRENAMIENTO MODELO FINAL
"""
print("entrenando modelo final")

scaler = MinMaxScaler().fit(X_train[best_case])

X_train_scaled = scaler.transform(X_train[best_case])
X_test_scaled = scaler.transform(X_test[best_case])
Y_train_scaled = scaler.transform(Y_train[best_case])
Y_test_scaled = scaler.transform(Y_test[best_case])

X_train_tensor = torch.FloatTensor(X_train_scaled)
Y_train_tensor = torch.FloatTensor(Y_train_scaled)
X_test_tensor = torch.FloatTensor(X_test_scaled)
Y_test_tensor = torch.FloatTensor(Y_test_scaled)

train_dataset = QAMDataset(X_train_tensor, Y_train_tensor)
test_dataset  = QAMDataset(X_test_tensor,  Y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

optimizer = torch.optim.Adam(
    best_model.parameters(),
    lr=learning_rate
    )

valores_trainloss = []
valores_testloss = []
EPOCHS = 100
for epoch in range(EPOCHS):

    best_model.train()
    train_loss = 0.0

    for batch_features, batch_targets in train_loader:

        batch_features = batch_features.to(DEVICE)
        batch_targets = batch_targets.to(DEVICE)

        optimizer.zero_grad()
        outputs = best_model(batch_features)

        loss = hybrid_loss(
            outputs,
            batch_targets
        )

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * batch_features.size(0)

    train_loss /= len(train_loader.dataset)

    # VALIDACIÓN
    best_model.eval()
    val_loss = 0.0

    with torch.no_grad():
        for batch_features, batch_targets in test_loader:

            batch_features = batch_features.to(DEVICE)
            batch_targets = batch_targets.to(DEVICE)

            outputs = best_model(batch_features)

            loss = hybrid_loss(
            outputs,
            batch_targets
            )

            val_loss += loss.item() * batch_features.size(0)

    val_loss /= len(test_loader.dataset)

    print(f"Epoch {epoch+1}: "
        f"TrainLoss={train_loss:.6f} "
        f"ValLoss={val_loss:.6f}")
    valores_trainloss.append(train_loss)
    valores_testloss.append(val_loss)

print(best_model)
os.makedirs(f"./resultados/modelos/", exist_ok=True)
torch.save(best_model, f"./resultados/modelos/{nombre_experimento}.pth")

"""
CREANDO DATOS
"""

print("creando datos")

"""
CARGA DE DATOS
"""
dataframe_ber = pd.DataFrame(columns=["dir", "subdir", "grid", "grid_equ", "%EVM_ideal", "%EVM_recibidos", "%EVM_original"])
for directory in sorted(direccion_base_datos.iterdir()):
    if directory.is_file() or (directory.name[-3:] != "GHz" and tipo_datos == "16QAM"):
        if directory.name == "single_ch":
            dir_name = "50GHz"
        else:
            continue
    else:
        dir_name = directory.name
    print(dir_name)
    for subdir in sorted(directory.iterdir()):
        if subdir.is_dir():
            continue
        print(subdir.name)
        if tipo_datos == "16QAM":
            file_path = Path(f"./resultados/datos/{nombre_experimento}/{dir_name[:-len("GHz")]}/{subdir.name[subdir.name.find("consY")+len("consY"):-len("dB.csv")]}.csv")
        else:
            file_path = Path(f"./resultados/datos/{nombre_experimento}/{dir_name[:-len("km")]}/{subdir.name[subdir.name.find("_snr")+len("_snr"):-len("dB.csv")]}.csv")
        if file_path.exists():

            """
            ARCHIVOS USADOS PARA ENTRENAR
            """
            data_filtrada = pd.read_csv(file_path, converters={'tx_test': ast.literal_eval, 'rx_test': ast.literal_eval})
            X = data_filtrada['tx_test'].to_numpy()
            X = np.array([[z[0], z[1]] for z in X])
            Y = data_filtrada['rx_test'].to_numpy()
            Y = np.array([[z[0], z[1]] for z in Y])
        else:
            """
            ARCHIVOS NO USADOS PARA ENTRENAR
            """
            """
            16QAM
            """
            if tipo_datos == "16QAM":
                rx, tx = dataloader16QAM(direccion_base_datos, dir_name[:-len("GHz")], subdir.name[subdir.name.find("consY")+len("consY"):-len("dB.csv")])

                """
                SINCRONIZACION DE DATOS
                """
                print("sincronizando datos")

                rotation_results = []
                for rot in [1, 1j, -1, -1j]:
                    rx_rotated = rx * rot

                    # Sincronización y alineación
                    tx_s, rx_s, delay, _, _ = sync_signals(tx, rx_rotated)

                    # Demodulación y cálculo de BER
                    b_ref = demodulate(tx_s, QAM16_CONSTELLATION)
                    b_rx  = demodulate(rx_s, QAM16_CONSTELLATION)

                    n = min(len(b_ref), len(b_rx))
                    if n == 0: continue

                    ber = np.mean(b_ref[:n] != b_rx[:n])
                    rotation_results.append({'ber': ber, 'delay': delay, 'rot':rot})

                if rotation_results:
                    best_case = min(rotation_results, key=lambda x: x['ber'])

                    if best_case['delay'] < 0:
                        # El receptor empezó después que el transmisor (o hay pérdida inicial)
                        rx_sync = (rx*best_case['rot'])[: len(tx) + best_case['delay']]
                        tx_sync = tx[-best_case['delay'] : -best_case['delay'] + len(rx_sync)]
                    else:
                        # El receptor tiene un retraso positivo
                        rx_sync = (rx*best_case['rot'])[best_case['delay'] : best_case['delay'] + len(tx)]
                        tx_sync = tx[: len(rx_sync)]
                X = np.array([[z.real, z.imag] for z in tx_sync])
                Y = np.array([[z.real, z.imag] for z in rx_sync])

                os.makedirs(f"./resultados/datos/{nombre_experimento}/{dir_name[:-len("GHZ")]}", exist_ok=True)

                data_filtrada = pd.DataFrame()
                data_filtrada["tx_test"] = pd.Series(X.tolist(), dtype='object')
                data_filtrada["rx_test"] = pd.Series(Y.tolist(), dtype='object')

                data_filtrada.to_csv(f"./resultados/datos/{nombre_experimento}/{dir_name[:-len("GHz")]}/{subdir.name[subdir.name.find("consY")+len("consY"):-len("dB.csv")]}.csv", index=False)

                """
                QPSK
                """
            else:
                if subdir.name.find("complex64") != -1:
                    continue
                rx_sync, tx_sync = dataloaderqps(direccion_base_datos, dir_name[:-len("km")], subdir.name[subdir.name.find("_snr")+len("_snr"):-len("dB.csv")])

                X = np.array([[z.real, z.imag] for z in tx_sync])
                Y = np.array([[z.real, z.imag] for z in rx_sync])

                os.makedirs(f"./resultados/datos/{nombre_experimento}/{dir_name[:-len("km")]}", exist_ok=True)

                data_filtrada = pd.DataFrame()
                data_filtrada["tx_test"] = pd.Series(X.tolist(), dtype='object')
                data_filtrada["rx_test"] = pd.Series(Y.tolist(), dtype='object')

                data_filtrada.to_csv(f"./resultados/datos/{nombre_experimento}/{dir_name[:-len("km")]}/{subdir.name[subdir.name.find("_snr")+len("_snr"):-len("dB.csv")]}.csv", index=False)

        """
        ECUALIZACION DE DATOS
        """
        print("ecualizando datos")

        X_test_scaled = scaler.transform(X)
        Y_test_scaled = scaler.transform(Y)

        X_test_tensor = torch.FloatTensor(X_test_scaled)
        Y_test_tensor = torch.FloatTensor(Y_test_scaled)

        test_dataset  = QAMDataset(X_test_tensor,  Y_test_tensor)

        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        eq_symbols = []
        best_model.eval()  # Poner el modelo en modo evaluación
        test_loss = 0.0
        with torch.no_grad():
            for batch_features, batch_targets in test_loader:
                outputs = best_model(batch_features)
                eq_symbols.extend(outputs.numpy())
                loss = hybrid_loss(
                outputs,
                batch_targets
                )
                test_loss += loss.item() * batch_features.size(0)

        eq_symbols = np.array(eq_symbols)
        test_loss = test_loss / len(test_loader.dataset)
        eq_symbols_is = scaler.inverse_transform(eq_symbols)
        data_filtrada["rx_equ"] = pd.Series(eq_symbols_is.tolist(), dtype='object')
        if tipo_datos == "16QAM":
            data_filtrada.to_csv(f"./resultados/datos/{nombre_experimento}/{dir_name[:-len("GHz")]}/{subdir.name[subdir.name.find("consY")+len("consY"):-len("dB.csv")]}.csv", index=False)
        else:
            data_filtrada.to_csv(f"./resultados/datos/{nombre_experimento}/{dir_name[:-len("km")]}/{subdir.name[subdir.name.find("_snr")+len("_snr"):-len("dB.csv")]}.csv", index=False)

        """
        CALCULO DE METRICAS
        """
        X_test_list = np.array([z[0]+z[1]*1j for z in X])
        eq_symbols_is_list = np.array([z[0]+z[1]*1j for z in eq_symbols_is])
        Y_test_list = np.array([z[0]+z[1]*1j for z in Y])

        acumulador_error_ideales_ecualizados = 0
        acumulador_error_recibidos_ecualizados = 0
        acumulador_error_ideales_recibidos = 0

        for index in range(len(eq_symbols_is_list)):
            acumulador_error_ideales_ecualizados += ((X_test_list[index].real-eq_symbols_is_list[index].real)**2)+((X_test_list[index].imag-eq_symbols_is_list[index].imag)**2)
            acumulador_error_recibidos_ecualizados += ((Y_test_list[index].real-eq_symbols_is_list[index].real)**2)+((Y_test_list[index].imag-eq_symbols_is_list[index].imag)**2)
            acumulador_error_ideales_recibidos += ((X_test_list[index].real-Y_test_list[index].real)**2)+((X_test_list[index].imag-Y_test_list[index].imag)**2)

        acumulador_error_ideales_ecualizados = (np.sqrt(acumulador_error_ideales_ecualizados/len(eq_symbols_is_list)))/0.9998489
        acumulador_error_recibidos_ecualizados = (np.sqrt(acumulador_error_recibidos_ecualizados/len(eq_symbols_is_list)))/0.9998489
        acumulador_error_ideales_recibidos = (np.sqrt(acumulador_error_ideales_recibidos /len(eq_symbols_is_list)))/0.9998489

        if tipo_datos == "16QAM":
            b_ref = demodulate(X_test_list, QAM16_CONSTELLATION)
            b_rx  = demodulate(eq_symbols_is_list, QAM16_CONSTELLATION)
            b_rx_y  = demodulate(Y_test_list, QAM16_CONSTELLATION)
        else:
            b_ref = demodulate(X_test_list, QPSK_CONSTELLATION)
            b_rx  = demodulate(eq_symbols_is_list, QPSK_CONSTELLATION)
            b_rx_y  = demodulate(Y_test_list, QPSK_CONSTELLATION)

        n = min(len(b_ref), len(b_rx))
        ber_grid_equ = np.mean(b_ref[:n] != b_rx[:n])

        n = min(len(b_ref), len(b_rx_y))
        ber_grid = np.mean(b_ref[:n] != b_rx_y[:n])

        if tipo_datos == "16QAM":
            dataframe_ber.loc[len(dataframe_ber)] = [dir_name, subdir.name[subdir.name.find("consY")+len("consY"):-len(".csv")], ber_grid, ber_grid_equ, acumulador_error_ideales_ecualizados, acumulador_error_recibidos_ecualizados, acumulador_error_ideales_recibidos]
        else:
            dataframe_ber.loc[len(dataframe_ber)] = [dir_name, subdir.name[subdir.name.find("_snr")+len("_snr"):-len(".csv")], ber_grid, ber_grid_equ, acumulador_error_ideales_ecualizados, acumulador_error_recibidos_ecualizados, acumulador_error_ideales_recibidos]
        dataframe_ber.to_csv(f"./resultados/datos/{nombre_experimento}.csv", index=False)

"""
GENERACION DE GRAFICOS
"""

fig, ax = plt.subplots()
ax.plot(list(range(0, 100)), valores_trainloss, "blue", label = "train")
ax.plot(list(range(0, 100)), valores_testloss, "green", label = "test")
ax.plot(list(range(0, 100)), [average_loss]*100, "red", label = "cv_promedio")
ax.grid()
ax.legend()
ax.set_ylabel("loss")
ax.set_title(nombre_experimento)
ax.set_xlabel("epoch")
os.makedirs("./resultados/imagenes/trainingloss/", exist_ok=True)
fig.savefig(f"./resultados/imagenes/trainingloss/{nombre_experimento}.jpg")



control = dataframe_ber.loc[0, "dir"]
xvalues = []
# yber = []
# yber2 = []
ytree = []
ytree2 = []
ysvm = []
#ysvm2 = []

for i in range(len(dataframe_ber)):
    if dataframe_ber.loc[i,"dir"] != control:
        print(control)
        fig, ax = plt.subplots()
        # ax.plot(xvalues, yber, "green", label = "grid")
        # ax.plot(xvalues, yber2, "yellow", label = "equ+grid")
        ax.plot(xvalues, ytree, "blue", label = "%EVM ideal")
        ax.plot(xvalues, ytree2, "red", label = "%EVM recibidos")
        ax.plot(xvalues, ysvm, "pink", label = "%EVM original")
        #ax.plot(xvalues, ysvm2, "teal", label = "equ+svm")

        ax.grid()
        ax.legend()
        ax.set_ylabel("log10(ber)")
        ax.set_title(control)
        if tipo_datos == "16QAM":
            ax.set_xlabel("OSNR")
            os.makedirs(f"./resultados/imagenes/BERvsOSNR/{nombre_experimento}", exist_ok=True)
            fig.savefig(f"./resultados/imagenes/BERvsOSNR/{nombre_experimento}/{control.strip()}.jpg")
        else:
            ax.set_xlabel("SNR")
            os.makedirs(f"./resultados/imagenes/BERvsSNR/{nombre_experimento}", exist_ok=True)
            fig.savefig(f"./resultados/imagenes/BERvsSNR/{nombre_experimento}/{control.strip()}.jpg")
        control = dataframe_ber.loc[i,"dir"]
        xvalues = []
        # yber = []
        # yber2 = []
        ytree = []
        ytree2 = []
        ysvm = []
        #ysvm2 = []

    else:
        xvalues.append(dataframe_ber.loc[i,"subdir"][:dataframe_ber.loc[i,"subdir"].find("dB")])
        # yber.append(np.log10(dataframe_ber.loc[i,"grid"]))
        # yber2.append(np.log10(dataframe_ber.loc[i,"grid_equ"]))
        ytree.append(np.log10(dataframe_ber.loc[i,"%EVM_ideal"]))
        ytree2.append(np.log10(dataframe_ber.loc[i,"%EVM_recibidos"]))
        ysvm.append(np.log10(dataframe_ber.loc[i,"%EVM_original"]))
        #ysvm2.append(np.log10(dataframe_ber.loc[i,"svm_equ"]))

fig, ax = plt.subplots()
# ax.plot(xvalues, yber, "green", label = "grid")
# ax.plot(xvalues, yber2, "yellow", label = "equ+grid")
ax.plot(xvalues, ytree, "blue", label = "%EVM ideal")
ax.plot(xvalues, ytree2, "red", label = "%EVM recibidos")
ax.plot(xvalues, ysvm, "pink", label = "%EVM original")
#ax.plot(xvalues, ysvm2, "teal", label = "equ+svm")

ax.grid()
ax.legend()
ax.set_ylabel("log10(%EVM)")
ax.set_title(control)
if tipo_datos == "16QAM":
    ax.set_xlabel("OSNR")
    os.makedirs(f"./resultados/imagenes/BERvsOSNR/{nombre_experimento}", exist_ok=True)
    fig.savefig(f"./resultados/imagenes/BERvsOSNR/{nombre_experimento}/{control.strip()}.jpg")
else:
    ax.set_xlabel("SNR")
    os.makedirs(f"./resultados/imagenes/BERvsSNR/{nombre_experimento}", exist_ok=True)
    fig.savefig(f"./resultados/imagenes/BERvsSNR/{nombre_experimento}/{control.strip()}.jpg")

