"""Feature arithmetic from PEECOM https://doi.org/10.5281/zenodo.22094342.
Provenance in PEECOM_FEATURE_PROVENANCE.json. Data loaders and corrections excluded.
"""
from __future__ import annotations
import logging,warnings
import numpy as np
import pandas as pd
from scipy import stats
def tqdm(values,**kwargs):return values
class _FeatureCore:
    def __init__(self):
        self.config={}
        self.logger=logging.getLogger('peecom_clean_features')
    def _extract_features_from_sensors(self, sensor_data: Dict[str, np.ndarray]) -> pd.DataFrame:
            """Extract features from sensor data with enhanced feature engineering"""
            from tqdm import tqdm
            import scipy.stats as stats

            features = {}
            feature_config = self.config.get(
                'preprocessing', {}).get('feature_extraction', {})

            for sensor_name, sensor_values in tqdm(sensor_data.items(), desc="Extracting features", unit="sensor"):
                sensor_type = sensor_name[:2]  # PS, TS, FS, etc.

                if sensor_type == 'PS':  # Pressure sensors (100Hz)
                    pressure_features = feature_config.get('pressure_sensors',
                                                           ['mean', 'std', 'min', 'max', 'skew', 'kurtosis', 'rms', 'median', 'q25', 'q75', 'iqr'])
                    for feature in pressure_features:
                        try:
                            if feature == 'mean':
                                features[f'{sensor_name}_mean'] = np.mean(
                                    sensor_values, axis=1)
                            elif feature == 'std':
                                features[f'{sensor_name}_std'] = np.std(
                                    sensor_values, axis=1)
                            elif feature == 'min':
                                features[f'{sensor_name}_min'] = np.min(
                                    sensor_values, axis=1)
                            elif feature == 'max':
                                features[f'{sensor_name}_max'] = np.max(
                                    sensor_values, axis=1)
                            elif feature == 'skew':
                                features[f'{sensor_name}_skew'] = stats.skew(
                                    sensor_values, axis=1)
                            elif feature == 'kurtosis':
                                features[f'{sensor_name}_kurtosis'] = stats.kurtosis(
                                    sensor_values, axis=1)
                            elif feature == 'rms':
                                features[f'{sensor_name}_rms'] = np.sqrt(
                                    np.mean(sensor_values**2, axis=1))
                            elif feature == 'median':
                                features[f'{sensor_name}_median'] = np.median(
                                    sensor_values, axis=1)
                            elif feature == 'q25':
                                features[f'{sensor_name}_q25'] = np.percentile(
                                    sensor_values, 25, axis=1)
                            elif feature == 'q75':
                                features[f'{sensor_name}_q75'] = np.percentile(
                                    sensor_values, 75, axis=1)
                            elif feature == 'iqr':
                                features[f'{sensor_name}_iqr'] = stats.iqr(
                                    sensor_values, axis=1)
                            elif feature == 'peak_to_peak':
                                features[f'{sensor_name}_peak_to_peak'] = np.ptp(
                                    sensor_values, axis=1)
                        except Exception as e:
                            self.logger.warning(
                                f"Failed to extract {feature} for {sensor_name}: {e}")
                            features[f'{sensor_name}_{feature}'] = np.zeros(
                                sensor_values.shape[0])

                elif sensor_type == 'EP':  # Motor power (100Hz)
                    motor_features = feature_config.get('motor_power',
                                                        ['mean', 'std', 'peak_power', 'energy', 'rms'])
                    for feature in motor_features:
                        try:
                            if feature == 'mean':
                                features[f'{sensor_name}_mean'] = np.mean(
                                    sensor_values, axis=1)
                            elif feature == 'std':
                                features[f'{sensor_name}_std'] = np.std(
                                    sensor_values, axis=1)
                            elif feature == 'peak_power':
                                features[f'{sensor_name}_peak'] = np.max(
                                    sensor_values, axis=1)
                            elif feature == 'energy':
                                features[f'{sensor_name}_energy'] = np.sum(
                                    sensor_values, axis=1)
                            elif feature == 'rms':
                                features[f'{sensor_name}_rms'] = np.sqrt(
                                    np.mean(sensor_values**2, axis=1))
                        except Exception as e:
                            self.logger.warning(
                                f"Failed to extract {feature} for {sensor_name}: {e}")
                            features[f'{sensor_name}_{feature}'] = np.zeros(
                                sensor_values.shape[0])

                elif sensor_type == 'FS':  # Flow sensors (10Hz)
                    flow_features = feature_config.get('flow_sensors',
                                                       ['mean', 'std', 'flow_rate_change', 'rms'])
                    for feature in flow_features:
                        try:
                            if feature == 'mean':
                                features[f'{sensor_name}_mean'] = np.mean(
                                    sensor_values, axis=1)
                            elif feature == 'std':
                                features[f'{sensor_name}_std'] = np.std(
                                    sensor_values, axis=1)
                            elif feature == 'flow_rate_change':
                                features[f'{sensor_name}_rate_change'] = np.std(
                                    np.diff(sensor_values, axis=1), axis=1)
                            elif feature == 'rms':
                                features[f'{sensor_name}_rms'] = np.sqrt(
                                    np.mean(sensor_values**2, axis=1))
                        except Exception as e:
                            self.logger.warning(
                                f"Failed to extract {feature} for {sensor_name}: {e}")
                            features[f'{sensor_name}_{feature}'] = np.zeros(
                                sensor_values.shape[0])

                elif sensor_type == 'TS':  # Temperature sensors (1Hz)
                    temp_features = feature_config.get('temperature_sensors',
                                                       ['mean', 'std', 'trend', 'min', 'max'])
                    for feature in temp_features:
                        try:
                            if feature == 'mean':
                                features[f'{sensor_name}_mean'] = np.mean(
                                    sensor_values, axis=1)
                            elif feature == 'std':
                                features[f'{sensor_name}_std'] = np.std(
                                    sensor_values, axis=1)
                            elif feature == 'trend':
                                # Linear trend over the cycle
                                trends = []
                                for cycle in sensor_values:
                                    if len(cycle) > 1:
                                        x = np.arange(len(cycle))
                                        trend = np.polyfit(x, cycle, 1)[0]
                                        trends.append(trend)
                                    else:
                                        trends.append(0.0)
                                features[f'{sensor_name}_trend'] = np.array(trends)
                            elif feature == 'min':
                                features[f'{sensor_name}_min'] = np.min(
                                    sensor_values, axis=1)
                            elif feature == 'max':
                                features[f'{sensor_name}_max'] = np.max(
                                    sensor_values, axis=1)
                        except Exception as e:
                            self.logger.warning(
                                f"Failed to extract {feature} for {sensor_name}: {e}")
                            features[f'{sensor_name}_{feature}'] = np.zeros(
                                sensor_values.shape[0])

                elif sensor_type == 'VS':  # Vibration sensor (1Hz)
                    vib_features = feature_config.get('vibration',
                                                      ['rms', 'peak', 'crest_factor', 'mean'])
                    for feature in vib_features:
                        try:
                            if feature == 'rms':
                                features[f'{sensor_name}_rms'] = np.sqrt(
                                    np.mean(sensor_values**2, axis=1))
                            elif feature == 'peak':
                                features[f'{sensor_name}_peak'] = np.max(
                                    np.abs(sensor_values), axis=1)
                            elif feature == 'crest_factor':
                                rms_vals = np.sqrt(
                                    np.mean(sensor_values**2, axis=1))
                                peak_vals = np.max(np.abs(sensor_values), axis=1)
                                features[f'{sensor_name}_crest'] = peak_vals / \
                                    (rms_vals + 1e-8)
                            elif feature == 'mean':
                                features[f'{sensor_name}_mean'] = np.mean(
                                    sensor_values, axis=1)
                        except Exception as e:
                            self.logger.warning(
                                f"Failed to extract {feature} for {sensor_name}: {e}")
                            features[f'{sensor_name}_{feature}'] = np.zeros(
                                sensor_values.shape[0])

                elif sensor_type in ['CE', 'CP', 'SE']:  # Efficiency sensors (1Hz)
                    eff_features = feature_config.get('efficiency',
                                                      ['mean', 'trend', 'std', 'min', 'max'])
                    for feature in eff_features:
                        try:
                            if feature == 'mean':
                                features[f'{sensor_name}_mean'] = np.mean(
                                    sensor_values, axis=1)
                            elif feature == 'trend':
                                trends = []
                                for cycle in sensor_values:
                                    if len(cycle) > 1:
                                        x = np.arange(len(cycle))
                                        trend = np.polyfit(x, cycle, 1)[0]
                                        trends.append(trend)
                                    else:
                                        trends.append(0.0)
                                features[f'{sensor_name}_trend'] = np.array(trends)
                            elif feature == 'std':
                                features[f'{sensor_name}_std'] = np.std(
                                    sensor_values, axis=1)
                            elif feature == 'min':
                                features[f'{sensor_name}_min'] = np.min(
                                    sensor_values, axis=1)
                            elif feature == 'max':
                                features[f'{sensor_name}_max'] = np.max(
                                    sensor_values, axis=1)
                        except Exception as e:
                            self.logger.warning(
                                f"Failed to extract {feature} for {sensor_name}: {e}")
                            features[f'{sensor_name}_{feature}'] = np.zeros(
                                sensor_values.shape[0])

                else:  # Other sensors
                    # Basic features for unrecognized sensors
                    try:
                        features[f'{sensor_name}_mean'] = np.mean(
                            sensor_values, axis=1)
                        features[f'{sensor_name}_std'] = np.std(
                            sensor_values, axis=1)
                    except Exception as e:
                        self.logger.warning(
                            f"Failed to extract basic features for {sensor_name}: {e}")
                        features[f'{sensor_name}_mean'] = np.zeros(
                            sensor_values.shape[0])
                        features[f'{sensor_name}_std'] = np.zeros(
                            sensor_values.shape[0])

            # ADDED: Extract advanced physics-based domain features
            # These capture hydraulic system dynamics and relationships
            self.logger.info(
                "Extracting advanced physics-based domain features...")
            features = self._add_physics_domain_features(features)

            return pd.DataFrame(features)

    def _add_physics_domain_features(self, features: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            """
            Add physics-based domain features for hydraulic system monitoring.
            These features capture physical relationships and system dynamics.
            """
            try:
                # Convert to numpy arrays for computation
                def get_feature(name):
                    """Safely get a feature, return zeros if not found"""
                    if name in features:
                        return features[name]
                    return np.zeros_like(list(features.values())[0])

                # ===== PRESSURE FEATURES =====
                # Pressure differentials reveal blockages, wear, and leaks
                if 'PS1_mean' in features and 'PS2_mean' in features:
                    features['pressure_diff_PS1_PS2'] = get_feature(
                        'PS1_mean') - get_feature('PS2_mean')
                if 'PS3_mean' in features and 'PS4_mean' in features:
                    features['pressure_diff_PS3_PS4'] = get_feature(
                        'PS3_mean') - get_feature('PS4_mean')
                if 'PS5_mean' in features and 'PS6_mean' in features:
                    features['pressure_diff_PS5_PS6'] = get_feature(
                        'PS5_mean') - get_feature('PS6_mean')

                # Pressure ratios reveal system efficiency and health
                if 'PS1_mean' in features and 'PS6_mean' in features:
                    features['pressure_ratio_PS1_PS6'] = get_feature(
                        'PS1_mean') / (get_feature('PS6_mean') + 1e-6)
                if 'PS3_mean' in features and 'PS5_mean' in features:
                    features['pressure_ratio_PS3_PS5'] = get_feature(
                        'PS3_mean') / (get_feature('PS5_mean') + 1e-6)

                # Pressure variance ratio (stability indicator)
                if 'PS1_std' in features and 'PS5_std' in features:
                    features['pressure_stability'] = get_feature(
                        'PS1_std') / (get_feature('PS5_std') + 1e-6)

                # Average pressure across all sensors
                ps_means = [v for k, v in features.items(
                ) if k.startswith('PS') and '_mean' in k]
                if ps_means:
                    features['avg_pressure'] = np.mean(ps_means, axis=0)
                    features['pressure_range'] = np.max(
                        ps_means, axis=0) - np.min(ps_means, axis=0)

                # ===== FLOW FEATURES =====
                # Flow balance detects leaks and blockages
                if 'FS1_mean' in features and 'FS2_mean' in features:
                    features['flow_balance'] = get_feature(
                        'FS1_mean') / (get_feature('FS2_mean') + 1e-6)
                    features['flow_diff'] = get_feature(
                        'FS1_mean') - get_feature('FS2_mean')

                # Flow variability (unstable flow indicates problems)
                if 'FS1_std' in features and 'FS2_std' in features:
                    features['flow_variability'] = get_feature(
                        'FS1_std') + get_feature('FS2_std')

                # ===== TEMPERATURE FEATURES =====
                # Temperature gradients reveal cooling system effectiveness
                if 'TS1_mean' in features and 'TS2_mean' in features:
                    features['temp_gradient_cooling_inlet_outlet'] = get_feature(
                        'TS1_mean') - get_feature('TS2_mean')
                if 'TS3_mean' in features and 'TS4_mean' in features:
                    features['temp_gradient_oil_tank'] = get_feature(
                        'TS3_mean') - get_feature('TS4_mean')

                # Average temperature (overall thermal load)
                ts_means = [v for k, v in features.items(
                ) if k.startswith('TS') and '_mean' in k]
                if ts_means:
                    features['avg_temperature'] = np.mean(ts_means, axis=0)
                    features['temp_range'] = np.max(
                        ts_means, axis=0) - np.min(ts_means, axis=0)

                # ===== EFFICIENCY FEATURES =====
                # Power efficiency metrics
                if 'EPS1_mean' in features and 'CE_mean' in features:
                    features['power_efficiency'] = get_feature(
                        'EPS1_mean') / (get_feature('CE_mean') + 1e-6)

                # Overall system efficiency
                if 'CE_mean' in features and 'CP_mean' in features and 'SE_mean' in features:
                    features['system_efficiency'] = (get_feature(
                        'CE_mean') + get_feature('CP_mean') + get_feature('SE_mean')) / 3.0

                # ===== INTERACTION FEATURES =====
                # Hydraulic power (pressure × flow) - key indicator
                if 'PS1_mean' in features and 'FS1_mean' in features:
                    features['hydraulic_power_PS1_FS1'] = get_feature(
                        'PS1_mean') * get_feature('FS1_mean')
                if 'PS5_mean' in features and 'FS2_mean' in features:
                    features['hydraulic_power_PS5_FS2'] = get_feature(
                        'PS5_mean') * get_feature('FS2_mean')

                # Thermal load (temperature × power)
                if 'TS1_mean' in features and 'EPS1_mean' in features:
                    features['thermal_load'] = get_feature(
                        'TS1_mean') * get_feature('EPS1_mean')

                # Pressure-temperature interaction (thermodynamic coupling)
                if 'PS1_mean' in features and 'TS1_mean' in features:
                    features['pressure_temp_coupling'] = get_feature(
                        'PS1_mean') * get_feature('TS1_mean')

                # ===== SYSTEM DYNAMICS FEATURES =====
                # Vibration-pressure interaction (mechanical stress)
                if 'VS1_mean' in features and 'PS1_mean' in features:
                    features['mechanical_stress'] = get_feature(
                        'VS1_mean') * get_feature('PS1_mean')

                # Flow-power interaction (pump efficiency)
                if 'FS1_mean' in features and 'EPS1_mean' in features:
                    features['pump_efficiency'] = get_feature(
                        'FS1_mean') / (get_feature('EPS1_mean') + 1e-6)

                # Cooling effectiveness (temperature drop per flow rate)
                if 'TS1_mean' in features and 'TS2_mean' in features and 'FS1_mean' in features:
                    temp_drop = get_feature('TS1_mean') - get_feature('TS2_mean')
                    features['cooling_effectiveness'] = temp_drop / \
                        (get_feature('FS1_mean') + 1e-6)

                self.logger.info(
                    f"Added {len([k for k in features.keys() if any(x in k for x in ['diff', 'ratio', 'balance', 'gradient', 'power', 'efficiency', 'coupling', 'stress'])])} physics-based domain features")

            except Exception as e:
                self.logger.warning(
                    f"Failed to add some physics-based features: {e}")

            return features

def clean_feature_matrix(channels):
    if not channels or any(np.asarray(v).ndim!=2 or not np.isfinite(v).all() for v in channels.values()):
        raise ValueError('Expected finite native-rate cycle arrays')
    before={k:np.asarray(v).copy() for k,v in channels.items()}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        frame=_FeatureCore()._extract_features_from_sensors(channels)
    repaired=[]
    for col in frame:
        bad=~np.isfinite(frame[col].to_numpy())
        if bad.any():
            sensor=col.split('_')[0]
            constant=np.ptp(channels[sensor],axis=1)==0 if sensor in channels else np.zeros(len(frame),bool)
            if not (col.endswith(('_skew','_kurtosis')) and np.all(constant[bad])):
                raise ValueError(f'Unexpected undefined feature: {col}')
            frame.loc[bad,col]=0.
            repaired.append({'feature':col,'rows':np.flatnonzero(bad).tolist(),'reason':'constant-cycle skew/kurtosis defined as0; raw unchanged'})
    assert all(np.array_equal(before[k],channels[k]) for k in channels)
    return frame.to_numpy(np.float64),list(frame.columns),{'constant_moment_convention':repaired,'raw_sensor_corrections':False,'synthetic_rows':0}
