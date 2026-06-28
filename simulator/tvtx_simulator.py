import numpy as np
import json, os, sys

np.random.seed(42)

os.environ['PYTHONIOENCODING'] = 'utf-8'

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__ if '__file__' in dir() else 'tvtx_simulator.py'))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)

# ============================================================
# TVTX Simulator v1.0
# Adaptive Signal Optimization for Next-Generation TV
# Transmission Systems in Dynamic Interference Environments
# ============================================================

# --- Physical Layer Parameters ---
MOD_SCHEMES = {
    'BPSK':   {'rate': 1,  'snr_thresh':  4.0, 'bias': 0.5},
    'QPSK':   {'rate': 2,  'snr_thresh':  8.0, 'bias': 0.3},
    '16QAM':  {'rate': 4,  'snr_thresh': 14.0, 'bias': 0.2},
    '64QAM':  {'rate': 6,  'snr_thresh': 20.0, 'bias': 0.1},
    '256QAM': {'rate': 8,  'snr_thresh': 26.0, 'bias': 0.05},
}

CODING_RATES = {
    '1/2': {'rate': 0.5, 'snr_gain': 3.0},
    '2/3': {'rate': 0.667, 'snr_gain': 2.0},
    '3/4': {'rate': 0.75, 'snr_gain': 1.5},
    '5/6': {'rate': 0.833, 'snr_gain': 1.0},
    '7/8': {'rate': 0.875, 'snr_gain': 0.5},
}

# Default coding rate mapping
DEFAULT_CR = '3/4'

# --- System Parameters ---
CARRIER_COUNT = 8192
GUARD_INTERVAL = 0.25
PILOT_RATIO = 0.08
SYMBOL_DURATION = 1e-3  # seconds
BANDWIDTH = 8e6  # 8 MHz

# --- Interference Types ---
INTERFERENCE_TYPES = {
    'none':     {'power_db': -40, 'duration': 0.0, 'label': 'No Interference'},
    'co_channel': {'power_db': -15, 'duration': 0.3, 'label': 'Co-Channel'},
    'adjacent': {'power_db': -20, 'duration': 0.4, 'label': 'Adjacent Channel'},
    'impulsive':{'power_db': -8,  'duration': 0.05, 'label': 'Impulsive Noise'},
    'jamming':  {'power_db': -5,  'duration': 0.5, 'label': 'Malicious Jamming'},
}

# --- OFDM Class ---
class OFDMSystem:
    def __init__(self, carrier_count=CARRIER_COUNT, gi=GUARD_INTERVAL):
        self.N = carrier_count
        self.gi = gi
        self.pilot_count = int(self.N * PILOT_RATIO)
        self.data_carriers = self.N - self.pilot_count

    def spectral_efficiency(self, mod_bits, code_rate):
        eta = self.data_carriers / self.N
        eta *= mod_bits * code_rate
        eta /= (1 + self.gi)
        return eta  # bits/s/Hz

    def throughput(self, eta, bandwidth=BANDWIDTH):
        return eta * bandwidth  # bps

# --- Channel Model ---
class DynamicChannel:
    def __init__(self, snr_base_db=22.0, fading_std=4.0, correlation=0.85):
        self.snr_base = snr_base_db
        self.fading_std = fading_std
        self.correlation = correlation
        self.snr_db = snr_base_db
        self.interference_db = -40
        self.interference_active = False
        self.interference_timer = 0
        self.fast_fading = 0.0

    def step(self, interferer=None):
        self.fast_fading = np.random.rayleigh(scale=2.0) * np.random.choice([1, -1])
        noise = np.random.normal(0, self.fading_std * (1 - self.correlation))
        self.snr_db = self.snr_base + noise + self.fast_fading
        self.snr_db = np.clip(self.snr_db, 0, 35)

        if interferer and interferer != 'none':
            if self.interference_timer <= 0:
                self.interference_active = np.random.random() < INTERFERENCE_TYPES[interferer]['duration']
                if self.interference_active:
                    self.interference_timer = np.random.randint(5, 20)
            else:
                self.interference_timer -= 1

            if self.interference_active:
                self.interference_db = INTERFERENCE_TYPES[interferer]['power_db']
                effective_snr = self._effective_snr()
                return effective_snr

        self.interference_db = -40
        return self.snr_db

    def _effective_snr(self):
        interference_linear = 10 ** (self.interference_db / 10)
        noise_linear = 10 ** ((30 - self.snr_db) / 10)
        total_noise = noise_linear + interference_linear
        eff_snr = 30 - 10 * np.log10(total_noise)
        return np.clip(eff_snr, 0, 40)

# --- Adaptive ModCoding ---
class AdaptiveModCoding:
    def __init__(self, target_ber=1e-4):
        self.target_ber = target_ber

    def select_modulation(self, snr_db):
        best = None
        for name, params in MOD_SCHEMES.items():
            if snr_db >= params['snr_thresh'] * (1 - params['bias']):
                best = name
        return best or 'BPSK'

    def select_coding(self, snr_db):
        best = None
        for name, params in CODING_RATES.items():
            eff_snr = snr_db + params['snr_gain']
            if eff_snr >= 4.0:
                best = name
        return best or '1/2'

    def ber_estimate(self, mod_name, cr_name, snr_db):
        mod = MOD_SCHEMES[mod_name]
        cr = CODING_RATES[cr_name]
        eff_snr = snr_db + cr['snr_gain']
        snr_linear = 10 ** (eff_snr / 10)
        if mod_name == 'BPSK':
            ber = 0.5 * np.exp(-snr_linear)
        elif mod_name == 'QPSK':
            ber = 0.5 * np.exp(-snr_linear / 2)
        elif mod_name == '16QAM':
            ber = 0.375 * np.exp(-snr_linear / 10)
        elif mod_name == '64QAM':
            ber = 0.25 * np.exp(-snr_linear / 21)
        else:  # 256QAM
            ber = 0.2 * np.exp(-snr_linear / 42)
        ber = np.clip(ber, 1e-10, 1.0)
        return ber

# --- QoE Model ---
class QoEModel:
    def __init__(self):
        self.resolution_map = {
            'SD':    {'width': 720,  'height': 480,  'min_mbps': 2.5},
            'HD':    {'width': 1280, 'height': 720,  'min_mbps': 5.0},
            'FullHD':{'width': 1920, 'height': 1080, 'min_mbps': 10.0},
            'UHD4K': {'width': 3840, 'height': 2160, 'min_mbps': 25.0},
        }

    def compute_qoe(self, throughput_bps, ber, latency_s=0.01):
        usable_tp = throughput_bps * (1 - ber)
        if usable_tp < self.resolution_map['SD']['min_mbps'] * 1e6:
            return 0.0, 'No Service'

        for res in ['UHD4K', 'FullHD', 'HD', 'SD']:
            if usable_tp >= self.resolution_map[res]['min_mbps'] * 1e6:
                bw_ratio = min(usable_tp / (self.resolution_map[res]['min_mbps'] * 1e6), 2.0)
                mos = 1.0 + 4.0 * (1.0 - np.exp(-1.5 * bw_ratio))
                mos *= (1.0 - min(ber * 1000, 0.5))
                mos *= (1.0 - min(latency_s / 0.1, 0.3))
                return np.clip(mos, 0, 5), res

        return 1.0, 'SD'

# --- Reinforcement Learning Agent ---
class RLAgent:
    def __init__(self, n_actions=8, lr=0.1, gamma=0.9, epsilon=0.2):
        self.n_actions = n_actions
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.q_table = np.zeros((100, n_actions))
        self.last_state = 0
        self.last_action = 0

    def state_idx(self, snr_db):
        return min(int(snr_db * 2.5), 99)

    def choose_action(self, snr_db):
        s = self.state_idx(snr_db)
        if np.random.random() < self.epsilon:
            a = np.random.randint(self.n_actions)
        else:
            a = np.argmax(self.q_table[s])
        self.last_state = s
        self.last_action = a
        return a

    def learn(self, snr_db, reward):
        s_next = self.state_idx(snr_db)
        s = self.last_state
        a = self.last_action
        td = reward + self.gamma * np.max(self.q_table[s_next]) - self.q_table[s, a]
        self.q_table[s, a] += self.lr * td

    def decode_action(self, action):
        mode_names = list(MOD_SCHEMES.keys())
        cr_names = list(CODING_RATES.keys())
        if action < 5:
            return mode_names[action], DEFAULT_CR
        else:
            return mode_names[action - 5], '5/6' if action < 8 else '7/8'

# --- Simulator ---
class TVTXSimulator:
    def __init__(self, interferer='none', adaptive=True, use_rl=False):
        self.interferer = interferer
        self.adaptive = adaptive
        self.use_rl = use_rl
        self.ofdm = OFDMSystem()
        self.channel = DynamicChannel()
        self.amc = AdaptiveModCoding()
        self.qoe = QoEModel()
        self.rl = RLAgent() if use_rl else None

        self.fixed_mod = '64QAM'
        self.fixed_cr = '3/4'

    def run_round(self):
        snr = self.channel.step(self.interferer)

        if self.adaptive:
            if self.use_rl and self.rl:
                action = self.rl.choose_action(snr)
                mod_name, cr_name = self.rl.decode_action(action)
            else:
                mod_name = self.amc.select_modulation(snr)
                cr_name = self.amc.select_coding(snr)
        else:
            mod_name = self.fixed_mod
            cr_name = self.fixed_cr

        ber = self.amc.ber_estimate(mod_name, cr_name, snr)

        mod = MOD_SCHEMES[mod_name]
        cr = CODING_RATES[cr_name]
        eta = self.ofdm.spectral_efficiency(mod['rate'], cr['rate'])
        tp = self.ofdm.throughput(eta)

        mos, resolution = self.qoe.compute_qoe(tp, ber)

        if self.use_rl and self.rl:
            reward = mos - 0.1 * (snr < 8)
            self.rl.learn(snr, reward)

        return {
            'snr_db': snr,
            'modulation': mod_name,
            'coding_rate': cr_name,
            'ber': ber,
            'spectral_eff': eta,
            'throughput_mbps': tp / 1e6,
            'mos': mos,
            'resolution': resolution,
        }

# --- Batch Simulation ---
def batch_simulation(rounds=2000, interferer='co_channel', adaptive=True, use_rl=False):
    sim = TVTXSimulator(interferer=interferer, adaptive=adaptive, use_rl=use_rl)
    results = []
    for _ in range(rounds):
        r = sim.run_round()
        results.append(r)

    avg_mos = np.mean([r['mos'] for r in results])
    avg_tp = np.mean([r['throughput_mbps'] for r in results])
    avg_ber = np.mean([r['ber'] for r in results])
    avg_snr = np.mean([r['snr_db'] for r in results])
    uhd_ratio = np.mean([1.0 for r in results if r['resolution'] in ['UHD4K', 'FullHD']])
    outage_ratio = np.mean([1.0 for r in results if r['mos'] < 1.5])
    mod_dist = {}
    for r in results:
        mod_dist[r['modulation']] = mod_dist.get(r['modulation'], 0) + 1
    for k in mod_dist:
        mod_dist[k] /= len(results)

    return {
        'avg_mos': avg_mos,
        'avg_throughput_mbps': avg_tp,
        'avg_ber': avg_ber,
        'avg_snr_db': avg_snr,
        'uhd_hd_ratio': uhd_ratio,
        'outage_ratio': outage_ratio,
        'modulation_distribution': mod_dist,
        'results': results,
    }

# --- Main Comparison ---
if __name__ == '__main__':
    interferers = ['none', 'co_channel', 'adjacent', 'impulsive', 'jamming']

    print("=" * 80)
    print("TVTX Simulator v1.0")
    print("Adaptive Signal Optimization for Next-Generation TV Transmission")
    print("=" * 80)

    for mode_label, adaptive, use_rl in [
        ('Static (64QAM 3/4)', False, False),
        ('Adaptive AMC', True, False),
        ('Adaptive + RL', True, True),
    ]:
        print(f"\n{'-' * 60}")
        print(f"Mode: {mode_label}")
        print(f"{'-' * 60}")
        print(f"{'Interferer':<18} {'MOS':<8} {'TP(Mbps)':<12} {'UHD/HD%':<10} {'BER':<10} {'Outage%':<10}")
        print(f"{'-' * 60}")

        for inf in interferers:
            stats = batch_simulation(interferer=inf, adaptive=adaptive, use_rl=use_rl)
            print(f"{inf:<18} {stats['avg_mos']:<8.3f} {stats['avg_throughput_mbps']:<12.1f} "
                  f"{stats['uhd_hd_ratio']*100:<10.1f} {stats['avg_ber']:<10.2e} {stats['outage_ratio']*100:<10.2f}")

    # === Detailed results table ===
    print(f"\n{'=' * 80}")
    print("Detailed Comparison Table")
    print(f"{'=' * 80}")
    print(f"{'Mode':<22} {'Interferer':<14} {'MOS':<8} {'TP(Mbps)':<12} {'UHD/HD%':<10} {'BER':<10} {'Outage%':<10}")
    print(f"{'-' * 80}")

    rows = []
    for mode_label, adaptive, use_rl in [
        ('Static (64QAM 3/4)', False, False),
        ('Adaptive AMC', True, False),
        ('Adaptive + RL', True, True),
    ]:
        for inf in interferers:
            stats = batch_simulation(interferer=inf, adaptive=adaptive, use_rl=use_rl)
            rows.append({
                'mode': mode_label, 'interferer': inf,
                'mos': stats['avg_mos'], 'tp': stats['avg_throughput_mbps'],
                'uhd': stats['uhd_hd_ratio']*100, 'ber': stats['avg_ber'],
                'outage': stats['outage_ratio']*100,
            })

    for r in rows:
        print(f"{r['mode']:<22} {r['interferer']:<14} {r['mos']:<8.3f} {r['tp']:<12.1f} "
              f"{r['uhd']:<10.1f} {r['ber']:<10.2e} {r['outage']:<10.2f}")

    # Summary statistics
    print(f"\n{'=' * 80}")
    print("Summary Statistics")
    print(f"{'=' * 80}")
    for mode_label, adaptive, use_rl in [
        ('Static (64QAM 3/4)', False, False),
        ('Adaptive AMC', True, False),
        ('Adaptive + RL', True, True),
    ]:
        group = [r for r in rows if r['mode'] == mode_label]
        avg_mos = np.mean([g['mos'] for g in group])
        avg_tp = np.mean([g['tp'] for g in group])
        print(f"{mode_label:<22}  AVG MOS: {avg_mos:.3f}  AVG TP: {avg_tp:.1f} Mbps")

    # Per-interferer comparison
    print(f"\n{'=' * 80}")
    print("Per-Interferer MOS Comparison")
    print(f"{'=' * 80}")
    print(f"{'Interferer':<18} {'Static':<10} {'AMC':<10} {'RL':<10} {'AMC Gain':<12} {'RL Gain':<12}")
    print(f"{'-' * 80}")

    static_rows = {r['interferer']: r for r in rows if r['mode'] == 'Static (64QAM 3/4)'}
    amc_rows = {r['interferer']: r for r in rows if r['mode'] == 'Adaptive AMC'}
    rl_rows = {r['interferer']: r for r in rows if r['mode'] == 'Adaptive + RL'}

    for inf in interferers:
        s = static_rows[inf]
        a = amc_rows[inf]
        r = rl_rows[inf]
        amc_gain = (a['mos'] - s['mos']) / s['mos'] * 100 if s['mos'] else 0
        rl_gain = (r['mos'] - s['mos']) / s['mos'] * 100 if s['mos'] else 0
        print(f"{inf:<18} {s['mos']:<10.3f} {a['mos']:<10.3f} {r['mos']:<10.3f} "
              f"{amc_gain:<+12.1f}% {rl_gain:<+12.1f}%")

    # === Save metrics to JSON ===
    metrics = {
        'simulator': 'TVTX v1.0',
        'description': 'Adaptive Signal Optimization for Next-Generation TV Transmission Systems in Dynamic Interference Environments',
        'comparison': rows,
        'summary': {}
    }
    for mode_label, adaptive, use_rl in [
        ('Static (64QAM 3/4)', False, False),
        ('Adaptive AMC', True, False),
        ('Adaptive + RL', True, True),
    ]:
        group = [r for r in rows if r['mode'] == mode_label]
        metrics['summary'][mode_label] = {
            'avg_mos': float(np.mean([g['mos'] for g in group])),
            'avg_throughput_mbps': float(np.mean([g['tp'] for g in group])),
            'avg_ber': float(np.mean([g['ber'] for g in group])),
        }

    metrics_path = os.path.join(PROJECT_DIR, 'figures', 'metrics.json')
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to: {metrics_path}")
