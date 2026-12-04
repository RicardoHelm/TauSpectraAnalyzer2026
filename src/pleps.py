"""
The PLEPS module provides tools to analyze PALS spectra obtained with PLEPS.
It requires Python 3.7 on Linux, Windows or Mac.
Author: Marcel Dickmann
Version: 3.1
Date: 08/Oct/2026 
"""


import numpy as np

import matplotlib.pyplot as plt

from matplotlib import gridspec

from scipy.optimize import curve_fit

from scipy import special

from scipy.special import gamma

from datetime import date

import re

import os



class spectrum:
    """ Contains all the information of a complete PLEPS spectrum file \n
        --> file_name, path, header, file_content, energy, header_file_name, \n
        channel_width, name"""
    
    def __init__(self, file_name, path):
        self.file_name = file_name
        self.path = path
        self.show_roi = False
                        
        # Open spectrum file
        file = self.path + self.file_name
        with open(file, 'r') as file:
            self.file_content = file.readlines()
            
        # Read data out of file content
        for i, line in enumerate(self.file_content):
            if "Eingestellter Wert" in line:
                self.energy = float(self.file_content[i][20:-1])
            elif "Kanalbreite" in line:
                self.channel_width = float(self.file_content[i][13:])
            elif "Probe" in line:
                self.name = self.file_content[i+1][6:-1]
            elif "Daten" in line:
                data = np.array(self.file_content[i + 1:len(self.file_content) + 1])
                data = np.array(list(map(int, data)))
                self.spect = data[::-1]
        
        # Set spectrum values
        self.first = self.__get_first_channel()
        self.last = self.__get_last_channel()
        self.number_data_ch = self.last - self.first
        self.peak_channel = np.argmax(self.spect)
        self.channels = self.__get_channel_vector()
        self.header_name = self.__get_header_name()
        
        # Print init information
        print( "\n### New PLEPS spectrum initialized ###")
        print(self)
                
    def __str__(self):
        information = ("File name: %s\n"
                       "File path: %s\n"
                       "Sample name: %s\n"
                       "Energy (keV): %s\n"
                       "Channel width (ps/ch): %s\n"
                       "Total channels: %s\n"
                       "First non-zero channel: %s\n"
                       "Last non-zero channel: %s\n"
                       "Total data channels: %s\n"
                       "Peak channel: %s\n"
                       "Total counts: %s") %(self.file_name, self.path,
                        self.name, self.energy, self.channel_width*1000,
                        len(self.spect), self.first, self.last, self.number_data_ch,
                        self.peak_channel, sum(self.spect))
        return information
    
    def __get_channel_vector(self):
        """ Returns a vector of channels """
        vector = np.arange(0, len(self.spect), 1)
        return vector
    
    def __get_first_channel(self):
        """ Returns the first non-zero channel """
        for i, value in enumerate(self.spect):
            if value > 0:
                first_data_ch = i
                break
        return first_data_ch
    
    def __get_last_channel(self):
        """ Returns the last non-zero channel """
        for i, value in enumerate(self.spect):
            if value > 0:
                last_data_ch = len(self.spect)-i
                break
        return last_data_ch
        
       
    def __get_header_name(self):
        """ Returns the header name for a given PLEPS spectrum """
        energy = '{:.2f}'.format(self.energy)
        header_name = "header" + str(energy) + ".dat"
        return header_name
    
    def show(self):
        """ Fast plot of the spectrum """
        plt.plot(self.channels, self.spect)
        if self.show_roi == True:
            plt.plot(np.arange(self.left_roi,self.right_roi,1), self.spect[self.left_roi:self.right_roi], color='red')
        
        plt.yscale('log')
        plt.xlim([self.first, self.last])
        plt.xlabel('channels (' + str(self.channel_width*1000) + ' ps/ch)')
        
    def mean(self, left_roi, right_roi):
        """ Returns the mean value of all channels between left and right roi
        and sets self.show_roi True"""
        self.left_roi = left_roi
        self.right_roi = right_roi
        mean = sum(self.spect[left_roi:right_roi])/len(self.spect[left_roi:right_roi])
        self.show_roi = True
        return mean

                
class resfunction:
    """Creates a resolution function using the data of a PLEPS header file """
    
    def __init__(self, header_file_name, header_path):
        self.file_name = header_file_name
        self.path = header_path

        # Open header file
        file = self.path + self.file_name
        with open(file, 'r') as file:
            self.file_content = file.readlines()
            
        # Read data out of file content
        self.channel_width = float(self.file_content[1][2:6])/100000
        for i, line in enumerate(self.file_content):
            if "E (keV):" in line:
                self.energy = float(self.file_content[i][10:-1])
                
            elif "COMMENT" in line:
                # Amplitudes of Gaussians
                amps = self.file_content[i+3][:-1]
                amps = re.findall(r"[+-]?\d+(?:\.\d+)?", amps)
                amps = np.array([float(i) for i in amps])
                not_zero = amps != 0
                self.amps = amps[not_zero]
                
                # Full width at half maximum and sigmas of Gaussians
                fwhms = self.file_content[i+2][:-1]
                fwhms = re.findall(r"[+-]?\d+(?:\.\d+)?", fwhms)
                fwhms = np.array([float(i) for i in fwhms])
                self.fwhms = fwhms[not_zero]*1000
                self.sigmas = self.fwhms/(2*np.sqrt(2*np.log(2)))
                
                #Shifts of Gaussians
                shifts = self.file_content[i+4][:-1]
                shifts = re.findall(r"[+-]?\d+(?:\.\d+)?", shifts)
                shifts = np.array([float(i) for i in shifts])
                self.shifts = shifts[not_zero]*1000
        
        self.__calc_components__()        
        
        # Print init information
        print( "\n### New resolution function initialized ###")
        print(self)
                
    @classmethod
    def from_values(cls, spectrum, fwhms, amps, shifts=None):
        """Creates IRF start values. Widths and shifts in ps, weights in percent."""
        rf = cls.__new__(cls)
        rf.file_name = 'IRF start values'
        rf.path = ''
        rf.file_content = []
        rf.energy = spectrum.energy
        rf.channel_width = spectrum.channel_width
        rf.fwhms = np.array(fwhms, dtype=float)
        rf.amps = np.array(amps, dtype=float)
        if shifts is None:
            shifts = np.zeros_like(rf.fwhms)
        rf.shifts = np.array(shifts, dtype=float)
        if (rf.fwhms.ndim != 1 or rf.fwhms.size == 0
                or rf.amps.shape != rf.fwhms.shape or rf.shifts.shape != rf.fwhms.shape):
            raise ValueError("Give one FWHM, weight and shift per Gaussian.")
        if (not np.all(np.isfinite(np.r_[rf.fwhms, rf.amps, rf.shifts]))
                or np.any(rf.fwhms <= 0) or np.any(rf.amps < 0)
                or not np.isclose(np.sum(rf.amps), 100, rtol=0, atol=1e-3)):
            raise ValueError("IRF widths must be positive and weights must sum to 100%.")
        rf.amps *= 100 / np.sum(rf.amps)
        rf.sigmas = rf.fwhms / (2 * np.sqrt(2 * np.log(2)))
        rf.__calc_components__()
        return rf

    def __str__(self):
        information = ("File name: %s\n"
                       "File path: %s\n"
                       "Amplitudes (%%): %s\n"
                       "Shifts (ps): %s\n"
                       "FWHMs (ps): %s\n"
                       "Energy (keV): %s\n"
                       "Channel width (ps/ch): %s\n") %(self.file_name,self.path,
                      self.amps, self.shifts, self.fwhms,
                      self.energy, self.channel_width*1000)
        return information
    
    def show(self):
        """Creates a plot figure of the resolution function components and shows it"""
          
        
        self.fig = plt.figure()
        
        
        for i in range(len(self.amps)):
            plt.plot(self.range, self.components[i])
            
            
        plt.plot(self.range, self.components[-1], color='black', linestyle=':')
            
        plt.yscale('log')
        plt.ylim([1e-5,1e0])
        
        plt.xlabel('time (ps)')
        plt.show()
        
    def __calc_components__(self):
        """Calculates the components and sum of the components as numerical values"""
 
        self.range = np.arange(-1000,1000,self.channel_width*1000)
        self.components = np.empty(shape=(len(self.amps)+1, len(self.range)))
        self.components.fill(0)
        
        
        
        for i, amp in enumerate(self.amps):
            shift = self.shifts[i]
            sigma = self.sigmas[i]
            self.components[i] = amp/100*np.exp(-(self.range-shift)**2/(2*sigma**2))
            self.components[-1] += self.components[i]


class fit_settings:
    """Start values for lifetimes, background and time zero channel """
    def __init__(self, start_fraction, stop_channel, free_lifetimes, fixed=None,
                 background=1, fix_bg=False, exrange=None, fixed_intensities=None,
                 fit_irf=None, fixed_t0=None):
        # An integer fits a complete IRF with that many Gaussians.
        # A dictionary selects individual parameters by Gaussian number (starts at 1).
        self.number_gaussians = None
        if isinstance(fit_irf, (int, np.integer)) and not isinstance(fit_irf, (bool, np.bool_)):
            if fit_irf < 1:
                raise ValueError("The number of IRF Gaussians must be at least 1.")
            self.number_gaussians = int(fit_irf)
            gaussians = list(range(1, self.number_gaussians + 1))
            # With a free t0, the first shift defines the time origin.
            self.fit_irf = {'fwhms': gaussians, 'amps': gaussians,
                            'shifts': gaussians[1:] if fixed_t0 is None else gaussians}
        else:
            self.fit_irf = dict(fit_irf or {})
            if set(self.fit_irf) - {'fwhms', 'amps', 'shifts'}:
                raise ValueError("fit_irf accepts only fwhms, amps and shifts.")
        self.fixed_t0 = fixed_t0
        if fixed_t0 is not None and not np.isfinite(fixed_t0):
            raise ValueError("fixed_t0 must be a finite channel number.")
        
        self.free_lifetimes = free_lifetimes
        
        if fixed is None:
            self.fixed_lifetimes = []
        else:
            self.fixed_lifetimes = fixed
        
        self.background = background
        self.number_lifetimes = len(free_lifetimes) + len(self.fixed_lifetimes)
        # Component numbers start at 1: fixed lifetimes first, then free lifetimes.
        # None (default) or {} leaves all intensities free.
        self.fixed_intensities = dict(fixed_intensities or {})
        for component, intensity in self.fixed_intensities.items():
            if not isinstance(component, (int, np.integer)) or not 1 <= component <= self.number_lifetimes:
                raise ValueError("Invalid component number in fixed_intensities.")
            if not np.isfinite(intensity) or not 0 <= intensity <= 100:
                raise ValueError("Fixed intensities must be between 0 and 100 percent.")
        total_fixed = sum(self.fixed_intensities.values())
        if len(self.fixed_intensities) == self.number_lifetimes:
            if not np.isclose(total_fixed, 100, rtol=0, atol=1e-8):
                raise ValueError("When all intensities are fixed, their sum must be 100 percent.")
        elif total_fixed >= 100:
            raise ValueError("Fixed intensities must sum to less than 100 percent when free components remain.")

        self.fix_bg = fix_bg
        self.excl = exrange
        self.start_frac = start_fraction
        self.stop_ch = stop_channel
        
        
        
    def __str__(self):
        self.info =  ("Start fit at fraction of peak: %s\n"
                      "Stop fit channel (ch): %s\n"
                      "Free lifetimes (ps): %s\n"
                      "Fixed lifetimes (ps): %s\n"
                      "Background (counts): %s\n"
                      "Background fixed: %s\n"
                      "Exclusion range (ch): %s") %(self.start_frac, self.stop_ch,
                                                    self.free_lifetimes,
                                       self.fixed_lifetimes, self.background,
                              self.fix_bg, self.excl)
        self.info += "\nFixed intensities (component: %%): %s" % self.fixed_intensities
        if self.number_gaussians is not None:
            self.info += "\nIRF Gaussians: %s" % self.number_gaussians
        if self.fit_irf:
            self.info += "\nFree IRF parameters (Gaussian numbers): %s" % self.fit_irf
        if self.fixed_t0 is not None:
            self.info += "\nFixed time zero channel: %s" % self.fixed_t0
        return self.info
    

class fit:
    """Fit of a PLEPS spectrum """
    def __init__(self, fit_settings, pleps_spectrum, resolution_function=None):
        number_gaussians = getattr(fit_settings, 'number_gaussians', None)
        if resolution_function is None:
            if number_gaussians is None:
                raise ValueError("Supply a resolution function or set fit_irf to the number of Gaussians.")
            fwhms = np.linspace(200.0, 360.0, number_gaussians)
            amps = np.geomspace(1.0, 0.1, number_gaussians)
            shifts = np.linspace(0.0, 100.0, number_gaussians)
            resolution_function = resfunction.from_values(
                pleps_spectrum, fwhms, 100 * amps / np.sum(amps), shifts
            )
        elif number_gaussians is not None and len(resolution_function.amps) != number_gaussians:
            raise ValueError("The resolution function must have as many Gaussians as fit_irf.")

        print("\n### Start new Fit ###")
        print("Fit start settings:")
        print("-------------------")
        print(fit_settings)
        print("-------------------")
        
        self.__set_parameters(fit_settings, pleps_spectrum, resolution_function)
        self.__set_start_channel()
        self.__set_fit_channel_vector()
        self.__set_fit_data()
        self.__cut_exclusion_range()
        self.__set_fit_int()
        self.__calc_errors()
        self.__calc_alpha_values()
        self.__set_time_zero_channel()
        self.__check_energy(pleps_spectrum, resolution_function)
        self.__check_channel_width(pleps_spectrum, resolution_function)  
        self.__do_fit()
        if not self.success:
            raise RuntimeError("Fit failed: " + str(self.fit_error)) from self.fit_error
        self.__calc_residuals()
        self.__calc_chi_square()
        self.__sort_values()
        self.print_results()
        
        self.__calc_full_model()
        
        
        
        
    
     
    def __set_parameters(self, fit_settings, pleps_spectrum, resolution_function):
        """Reads input parameters and writes them into self.variables """
        
        self.number_lifetimes = fit_settings.number_lifetimes
        self.number_free_lifetimes = len(fit_settings.free_lifetimes)
        self.number_fixed_lifetimes = len(fit_settings.fixed_lifetimes)
        self.fixed_lifetimes = fit_settings.fixed_lifetimes
        self.fix_bg = fit_settings.fix_bg
        self.start_fr = fit_settings.start_frac
        self.stop_ch = fit_settings.stop_ch
        self.fit_start_lifetimes = fit_settings.free_lifetimes
        self.fit_background = fit_settings.background
        self.excl = fit_settings.excl
        self.settings = fit_settings.info
        self.fixed_intensities = fit_settings.fixed_intensities
        self.free_intensity_indices = [
            i for i in range(self.number_lifetimes)
            if i + 1 not in self.fixed_intensities
        ]
        self.remaining_intensity = 1 - sum(self.fixed_intensities.values()) / 100
        if self.free_intensity_indices:
            self.alpha_matrix = np.zeros((self.number_lifetimes, len(self.free_intensity_indices)))
            for column, component in enumerate(self.free_intensity_indices):
                self.alpha_matrix[component, column] = 1
            for component, intensity in self.fixed_intensities.items():
                self.alpha_matrix[component - 1, :] = intensity / 100 / self.remaining_intensity
        else:
            self.alpha_matrix = np.array([
                self.fixed_intensities[i + 1] / 100
                for i in range(self.number_lifetimes)
            ])[:, None]
        self.number_alpha_parameters = self.alpha_matrix.shape[1]

        
        self.spect = pleps_spectrum.spect
        self.channel_width = pleps_spectrum.channel_width
        self.spec_file = pleps_spectrum.file_name
        
        self.rfunct = resolution_function
        self.fixed_t0 = getattr(fit_settings, "fixed_t0", None)
        self.__set_irf_parameters(getattr(fit_settings, "fit_irf", {}))
        self.energy = pleps_spectrum.energy
        self.name = pleps_spectrum.name
        
        
    def __set_irf_parameters(self, fit_irf):
        """Prepare the Gaussian parameters in the order used by the fit."""
        self.start_irf = {
            'fwhms': np.array(self.rfunct.fwhms if hasattr(self.rfunct, 'fwhms')
                              else self.rfunct.sigmas * (2 * np.sqrt(2 * np.log(2))),
                              dtype=float),
            'shifts': np.array(self.rfunct.shifts, dtype=float),
            'amps': np.array(self.rfunct.amps, dtype=float),
        }
        number_gaussians = len(self.start_irf['amps'])
        self.free_irf = {}
        for key in self.start_irf:
            indices = list(fit_irf.get(key, []))
            if any(not isinstance(i, (int, np.integer)) or not 1 <= i <= number_gaussians
                   for i in indices) or len(set(indices)) != len(indices):
                raise ValueError("Invalid Gaussian numbers for fit_irf['%s']." % key)
            self.free_irf[key] = np.array(indices, dtype=int) - 1

        self.fit_irf = any(len(indices) for indices in self.free_irf.values())
        self.bounded_fit = self.fit_irf or self.fixed_t0 is not None
        self.free_irf_amp = self.free_irf['amps']
        self.start_irf_fractions = []
        self.remaining_irf_amp = 0.0
        if not self.fit_irf:
            return

        if (not np.all(np.isfinite(np.r_[self.start_irf['fwhms'],
                                       self.start_irf['shifts'], self.start_irf['amps']]))
                or np.any(self.start_irf['fwhms'] <= 0)
                or np.any(self.start_irf['amps'] < 0)
                or not np.isclose(np.sum(self.start_irf['amps']), 100, rtol=0, atol=1e-3)):
            raise ValueError("IRF widths must be positive and weights must sum to 100%.")
        if len(self.free_irf['shifts']) == number_gaussians and self.fixed_t0 is None:
            raise ValueError("Fix one Gaussian shift or set fixed_t0 to define the time origin.")

        if len(self.free_irf_amp):
            fixed = np.ones(number_gaussians, dtype=bool)
            fixed[self.free_irf_amp] = False
            self.remaining_irf_amp = 100 - np.sum(self.start_irf['amps'][fixed])
            if self.remaining_irf_amp <= 0:
                raise ValueError("Fixed Gaussian weights leave no weight for free Gaussians.")
            weights = self.start_irf['amps'][self.free_irf_amp]
            total = np.sum(weights)
            for i, weight in enumerate(weights[:-1]):
                fraction = weight / total if total > 0 else 1 / (len(weights) - i)
                self.start_irf_fractions.append(np.clip(fraction, 1e-4, 1 - 1e-4))
                total -= weight

    def __irf_values(self, args):
        """Return FWHMs, shifts and weights for the current fit parameters."""
        irf = {key: values.copy() for key, values in self.start_irf.items()}
        for key in ('fwhms', 'shifts'):
            count = len(self.free_irf[key])
            irf[key][self.free_irf[key]] = args[:count]
            args = args[count:]

        if len(self.free_irf_amp):
            # The last selected weight is the remainder, so the sum stays 100%.
            remaining = self.remaining_irf_amp
            for index, fraction in zip(self.free_irf_amp[:-1], args):
                irf['amps'][index] = remaining * fraction
                remaining -= irf['amps'][index]
            irf['amps'][self.free_irf_amp[-1]] = remaining
        return irf

    def __unpack_fit(self, args):
        n = self.number_free_lifetimes
        k = self.number_alpha_parameters
        lifetimes = np.concatenate((self.fixed_lifetimes, args[:n]))
        alphas = self.alpha_matrix @ args[n:n + k]
        t0 = self.fixed_t0 if self.t0_index is None else args[self.t0_index]
        bg = self.fit_background if self.bg_index is None else args[self.bg_index]
        irf = self.__irf_values(args[self.irf_index:]) if self.fit_irf else self.start_irf
        return lifetimes, alphas, t0, bg, irf

    def __evaluate_fit(self, channels, lifetimes, alphas, t0, bg, irf):
        if self.bounded_fit:
            return self.__fit_model_irf(channels, lifetimes, alphas, t0, bg, irf)
        return self.__fit_model(channels, lifetimes, alphas, t0, bg)

    def __fit_handler(self, channels, *args):
        return self.__model_on_fit_channels(channels, self.__unpack_fit(np.asarray(args)))[-1]

    def __model_on_fit_channels(self, channels, parameters):
        if self.excl is not None and not self.bounded_fit:
            return self.__reduce_data(self.__evaluate_fit(self.__extend_data(), *parameters))
        return self.__evaluate_fit(channels, *parameters)

    def __do_fit(self):
        """Fit the selected spectrum and retain its fitted parameters."""
        if self.free_intensity_indices:
            start_alpha_parameters = np.full(
                self.number_alpha_parameters,
                np.sum(self.start_alphas) * self.remaining_intensity / self.number_alpha_parameters
            )
        else:
            start_alpha_parameters = np.array([np.sum(self.start_alphas)])

        start_values = list(self.fit_start_lifetimes) + list(start_alpha_parameters)
        lower = [1e-3] * self.number_free_lifetimes + [0] * self.number_alpha_parameters
        upper = [np.inf] * len(start_values)

        self.t0_index = None
        if self.fixed_t0 is None:
            self.t0_index = len(start_values)
            start_values.append(self.start_t0)
            lower.append(-np.inf)
            upper.append(np.inf)
        self.bg_index = None
        if not self.fix_bg:
            self.bg_index = len(start_values)
            start_values.append(self.fit_background)
            lower.append(0)
            upper.append(np.inf)
        self.irf_index = len(start_values)

        for key, minimum in (('fwhms', 1e-3), ('shifts', -np.inf)):
            indices = self.free_irf[key]
            start_values.extend(self.start_irf[key][indices])
            lower.extend([minimum] * len(indices))
            upper.extend([np.inf] * len(indices))
        start_values.extend(self.start_irf_fractions)
        lower.extend([0] * len(self.start_irf_fractions))
        upper.extend([1] * len(self.start_irf_fractions))
        self.number_fit_parameters = len(start_values)

        print("Try to fit data...", end="")
        try:
            if self.bounded_fit:
                if (np.any(np.asarray(start_values) < lower)
                        or self.fit_background < 0
                        or np.any(np.asarray(self.fixed_lifetimes) <= 0)
                        or np.sum(start_alpha_parameters) <= 0):
                    raise ValueError("Use positive lifetime and signal starts and a nonnegative background.")
                if len(self.fit_data) <= self.number_fit_parameters:
                    raise ValueError("The fit needs more data channels than free parameters.")
                popt, pcov = curve_fit(
                    self.__fit_handler, self.channels, self.fit_data, sigma=self.errors,
                    p0=start_values, bounds=(lower, upper), method='trf', x_scale='jac',
                    max_nfev=20000
                )
            else:
                popt, pcov = curve_fit(
                    self.__fit_handler, self.channels, self.fit_data, sigma=self.errors,
                    p0=start_values, maxfev=20000
                )

            parameters = self.__unpack_fit(popt)
            (self.result_lifetimes, self.result_alphas, self.result_t0,
             self.result_bg, irf) = parameters
            self.result_irf_fwhms = irf['fwhms']
            self.result_irf_shifts = irf['shifts']
            self.result_irf_amps = irf['amps']
            self.result_intensities = self.result_alphas / sum(self.result_alphas) * 100
            self.model = self.__model_on_fit_channels(self.channels, parameters)
            self.complete_fit = self.__evaluate_fit(
                np.arange(self.start_ch, self.stop_ch, 1), *parameters
            )[-1]
            self.__calc_fit_errors(pcov)

            self.success = True
            print("Successful! \n")
        except Exception as exc:
            self.fit_error = exc
            self.success = False
            print("Failed: %s: %s" % (type(exc).__name__, exc))

    def print_results(self):
        """Prints the fit results"""
        
        if self.success == True:
            
            self.results = ("Fit results: \n"
                            "-----------\n"
                            "Reduced Chi²: %s\n"
                            "Time zero channel: %s\n"
                            "Lifetimes (ps): [%s]\n"
                            "Errors (ps): [%s]\n"
                            "Intensities (%%): [%s]\n"
                            "Errors (%%): [%s]\n"
                            "Background (counts): %s\n") %(np.round(self.chi2, decimals=4),
                                                            np.round(self.result_t0),
                                                            ", ".join(map(str,np.round(self.result_lifetimes, decimals=2))),
                                                            ", ".join(map(str,np.round(self.fit_err_lt, decimals=2))),
                                                            ", ".join(map(str,np.round(self.result_intensities, decimals=2))),
                                                            ", ".join(map(str,np.round(self.fit_err_int, decimals=2))),
                                                            np.round(self.result_bg, decimals=2))
                            
                            
            self.results += "Mean lifetime (ps): %.2f +/- %.2f\n" % (
                self.result_mean_lifetime, self.fit_err_mean_lifetime
            )
            if self.fit_irf:
                self.results += "IRF FWHMs (ps): %s\n" % np.round(self.result_irf_fwhms, 3)
                self.results += "IRF shifts (ps): %s\n" % np.round(self.result_irf_shifts, 3)
                self.results += "IRF weights (%%): %s\n" % np.round(self.result_irf_amps, 5)
            print(self.results)
        
        
        else:
            
            self.results = ""
        
        """Warnings"""
        if self.chi2 >= 2.0:
            print("\033[31mWARNING: bad Chi² of %s !!!\033[0m" % (np.round(self.chi2, decimals=4)))
            
        if sum(self.result_intensities) >= 100.1:
            print("\033[31mWARNING: sum of intensities > 100% !!!\033[0m")

        if (self.result_intensities < 0).any():
            print("\033[31mWARNING: negative intensities !!!\033[0m")          
    
    def __calc_full_model(self):
        """Calculate all fitted components across the full spectrum."""
        irf = {'fwhms': self.result_irf_fwhms, 'shifts': self.result_irf_shifts,
               'amps': self.result_irf_amps}
        self.full_model = self.__evaluate_fit(
            np.arange(len(self.spect)), self.result_lifetimes, self.result_alphas,
            self.result_t0, self.result_bg, irf
        )
        
        
    def __calc_residuals(self):
        """Calculates the fit residuals"""
        self.residuals = (self.fit_data - self.model[-1])/self.errors
        
    def __calc_chi_square(self):
        degree_of_freedom = len(self.fit_data) - self.number_fit_parameters
        self.chi2 = np.sum(self.residuals**2) / degree_of_freedom
    
    def __fit_model(self, channels, lifetimes, alphas, time_zero_channel, background):
        """ Creates a positron lifetime spectrum model for the fit """
        number_components = len(lifetimes) + 2 #lifetime components plus background plus total spectrum
        
        channels = np.concatenate((channels, channels[-1]+1), axis=None)
        
        model = np.array([[0. for x in range(len(channels)-1)] for y in range(number_components)])
        
        sigmas = self.rfunct.sigmas/self.channel_width/1000
        shifts = self.rfunct.shifts/self.channel_width/1000
        amps = self.rfunct.amps/100
        t0 = time_zero_channel
        lifetimes = lifetimes/self.channel_width/1000
        
        for j, lt_j in enumerate(lifetimes): 
            f_j = np.array([0. for x in range(len(channels)-1)])
            for i, amp_i in enumerate(amps):
                phi_j = self.__phi(channels-t0-shifts[i], 1/lt_j, sigmas[i])
                f_j += amp_i*(phi_j[0:-1]-phi_j[1:]+special.erfc((channels[0:-1]-t0-shifts[i])/np.sqrt(2)/sigmas[i])-special.erfc((channels[1:]-t0-shifts[i])/np.sqrt(2)/sigmas[i]))
            model[j] = 0.5*alphas[j]*f_j
        
        model[-2] = background
        
        for i in range(len(model)-1):
            model[-1] += model[i]
        
        return model
        
    
    def __fit_model_irf(self, channels, lifetimes, alphas, t0, bg, irf):
        """Integrate the lifetime model over each channel for a variable IRF."""
        n = len(channels)
        contiguous = channels[-1] - channels[0] == n - 1
        if contiguous:
            edges = np.append(channels, channels[-1] + 1)
        else:
            # Each included channel ends one channel later, even beside a gap.
            edges = np.concatenate((channels, channels + 1))

        ps_per_channel = self.channel_width * 1000
        sigmas = irf['fwhms'] / (2 * np.sqrt(2 * np.log(2)) * ps_per_channel)
        shifts = irf['shifts'] / ps_per_channel
        weights = irf['amps'] / 100
        z = (edges - t0 - shifts[:, None]) / sigmas[:, None]
        gaussian_tail = special.ndtr(-z)
        gaussian_exp = np.exp(-0.5 * z**2)

        model = np.empty((len(lifetimes) + 2, n))
        for j, lifetime in enumerate(lifetimes):
            ratio = sigmas[:, None] * ps_per_channel / lifetime
            x = (ratio - z) / np.sqrt(2)
            # Two equivalent forms keep the exponential and erfc finite.
            positive = x >= 0
            tail = np.empty_like(x)
            tail[positive] = gaussian_exp[positive] * special.erfcx(x[positive])
            exponent = ratio * (0.5 * ratio - z)
            tail[~positive] = np.exp(exponent[~positive]) * special.erfc(x[~positive])
            survival = gaussian_tail + 0.5 * tail
            if contiguous:
                bins = survival[:, :-1] - survival[:, 1:]
            else:
                bins = survival[:, :n] - survival[:, n:]
            model[j] = alphas[j] * np.sum(weights[:, None] * bins, axis=0)

        model[-2] = bg
        model[-1] = np.sum(model[:-1], axis=0)
        return model

    def __phi(self,u,lambd,sigma):
        """ Phi function necessary to calculate the model function """
        phi = np.exp(-lambd*u + 0.5*lambd**2*sigma**2)*special.erfc((lambd*sigma**2-u)/np.sqrt(2)/sigma)
        return phi 
        
    
    def __set_start_channel(self):
        """Find the first channel at or below the chosen fraction of the peak."""
        i = np.argmax(self.spect)
        threshold = self.start_fr * self.spect[i]
        while i > 0 and self.spect[i] > threshold:
            i -= 1
        self.start_ch = i

    def __set_fit_channel_vector(self):
        """ Creates a channel vector for the fit data """
        vector = np.arange(self.start_ch, self.stop_ch + 1, 1)
        self.channels = vector
        
    
    def __set_fit_data(self):
        """ Sets the data range chosen for the fit """
        fit_data = self.spect[self.start_ch : self.stop_ch +1]
        self.fit_data = fit_data
    
    def __set_fit_int(self):
        """ Create equal start intensities for each lifetime component """
        intensities = np.array([(1/(self.number_lifetimes)) for x in range(self.number_lifetimes)])
        self.fit_start_intensities = intensities
    
    def __calc_alpha_values(self):
        """ Calculates the alpha values, necessary for the fit, out of the intensities """
        alphas = 0.5*self.fit_start_intensities*sum(self.spect-self.fit_background)
        self.start_alphas = alphas
    
    def __calc_errors(self):
        """ Calculates the statistical errors for each data point.
            If the value is zero, the error is 1 """
        e = [0. for x in range(len(self.fit_data))]    
        for i, y_i in enumerate(self.fit_data, start=0):  
            if y_i == 0:
                e[i] = 1
            else:
                e[i]=np.sqrt(y_i)
        self.errors = np.array(e)
    
    def __get_residuals(self, lifetimes, intensities, t0, background):
        """ Returns the residuals, calculated by a set of data points and a model function """
        return 1
    
    def __set_time_zero_channel(self):
        """ Calculates the start value for the time zero channel """
        t0 = np.argmax(self.spect) - 4
        self.start_t0 = t0
    
        
    def __calc_fit_errors(self, covariance_matrix):
        n = self.number_free_lifetimes
        k = self.number_alpha_parameters
        errors = np.sqrt(np.diag(covariance_matrix))
        self.fit_err_lt = np.concatenate((np.zeros(self.number_fixed_lifetimes), errors[:n]))
        self.fit_err_t0 = 0.0 if self.t0_index is None else errors[self.t0_index]
        self.fit_err_bg = 0.0 if self.bg_index is None else errors[self.bg_index]
        alpha_covariance = (
            self.alpha_matrix @ covariance_matrix[n:n + k, n:n + k] @ self.alpha_matrix.T
        )
        self.fit_err_alphas = np.sqrt(np.maximum(np.diag(alpha_covariance), 0))
        total = np.sum(self.result_alphas)
        intensity_jacobian = 100 * (
            np.eye(self.number_lifetimes) / total
            - self.result_alphas[:, None] / total**2
        )
        intensity_covariance = intensity_jacobian @ alpha_covariance @ intensity_jacobian.T
        self.fit_err_int = np.sqrt(np.maximum(np.diag(intensity_covariance), 0))
        for component in self.fixed_intensities:
            self.fit_err_int[component - 1] = 0.0

        # These arrays are still in the fit order, before sorting by lifetime.
        self.result_mean_lifetime = np.dot(self.result_lifetimes, self.result_alphas) / total
        gradient = np.zeros(len(errors))
        gradient[:n] = self.result_alphas[self.number_fixed_lifetimes:] / total
        if len(self.free_intensity_indices) > 1:
            gradient[n:n + k] = (
                (self.result_lifetimes - self.result_mean_lifetime)
                @ self.alpha_matrix / total
            )
        relevant = gradient != 0
        covariance = covariance_matrix[np.ix_(relevant, relevant)]
        if np.all(np.isfinite(covariance)):
            variance = gradient[relevant] @ covariance @ gradient[relevant]
            self.fit_err_mean_lifetime = np.sqrt(max(variance, 0.0))
        else:
            self.fit_err_mean_lifetime = np.nan


    def __check_energy(self, spectrum, resolution_function):
        """ Checks if spectrum and resolution function have the same energy """
        print("Check if spectrum and resolution function have identical energies...", end="")
        if spectrum.energy == resolution_function.energy:
            print("True")
            return True
        else:
            print("False")
            return False
        
    def __check_channel_width(self, spectrum, resolution_function):
        """ Checks if spectrum and resolution function have the same channel width """
        print("Check if spectrum and resolution function have identical channel widths...", end="")
        if spectrum.channel_width == resolution_function.channel_width:
            print("True")
            return True
        else:
            print("False")
            return False
        
        
    def __str__(self):
        information = ("Fit lifetimes (ps): %s\n"
                      "Fit intensities (%%): %s\n"
                      "Fit background (counts): %s\n"
                      "Fit time zero channel: %s\n"
                      "Spectrum peak channel: %s\n"
                      "Reduced Chi²: ")  %(np.round(self.result_lifetimes, decimals=2),
                                     np.round(self.result_intensities, decimals=2), 
                                     np.round(self.result_bg, decimals=2),
                              np.round(self.result_t0), np.argmax(self.spect))
        return information
    
    def __sort_values(self):
        """Sorts the lifetime and intensitie values from low to high with respect to the lifetime"""
        self.result_lifetimes, self.result_alphas, self.result_intensities, self.fit_err_lt, self.fit_err_int = zip(
                *sorted(zip(self.result_lifetimes, self.result_alphas, self.result_intensities, self.fit_err_lt, self.fit_err_int)))
        self.result_lifetimes = np.array(self.result_lifetimes) 
        self.result_alphas = np.array(self.result_alphas)
        self.result_intensities = np.array(self.result_intensities)   
        self.fit_err_lt = np.array(self.fit_err_lt)
        self.fit_err_int = np.array(self.fit_err_int)
        
    def __cut_exclusion_range(self):
        """Cuts the chosen exclusion range out of the fit data and channel vector"""
        if self.excl == None:
            return None
        
        print('Set exclusion range(s)...', end="")
        self.excl_values = [0. for x in range(int(len(self.excl)/2))]
        
        try:
            
            for i in range(1, int(len(self.excl)/2+1)):
                
                ch1 = int(np.where(self.channels == self.excl[2*i-2])[0]) 
                ch2 = int(np.where(self.channels == self.excl[2*i-1])[0])
                
                self.excl_values[i-1] = self.fit_data[ch1+1] #values for necessary for fit
                
                index = np.arange(ch1, ch2, 1)
                self.channels = np.delete(self.channels, index)
                self.fit_data = np.delete(self.fit_data, index)
                                
            print('Successful!')

        
        except:
            print('Failed!')

    def __extend_data(self):
        """Returns additional channel points for the fit, necessary if exclusion
        range is used!"""
        
        channels = self.channels
                
        for i in range(1, int(len(self.excl)/2+1)):
            
            index = int(np.where(channels == self.excl[2*i-2]-1)[0] + 1)
            
            
            
            channels = np.concatenate((channels[:index],
                                           self.excl[2*i-2], channels[index:]),
                                           axis=None)
            
            
        return channels
        
            
            
    def __reduce_data(self, model):
        """Removes the additional needless points
        from the model caused by the exclusion range"""
        
        for i in range(1, int(len(self.excl)/2+1)):
            
            index = int(np.where(self.channels == self.excl[2*i-2]-1)[0]+1)
            
            
            model = np.delete(model, index, axis=1)
            
        
        return model

    def save_header(self, name, path=None):
        """Write a PLEPS header with the fitted IRF and lifetimes."""
        if path is not None:
            name = os.path.join(path, name)

        # Drop Gaussian weights that would round to zero in the header.
        weights = np.round(self.result_irf_amps, 5)
        active = weights > 0
        weights = weights[active]
        fwhms = np.round(self.result_irf_fwhms[active] / 1000, 5)
        shifts = self.result_irf_shifts[active] / 1000
        lifetimes = np.round(self.result_lifetimes / 1000, 5)
        if not (1 <= len(weights) <= 7 and 1 <= len(lifetimes) <= 7):
            raise ValueError("The PLEPS header has seven slots per parameter row.")
        weights[np.argmax(weights)] += 100 - np.sum(weights)
        if np.any(fwhms <= 0) or np.any(lifetimes <= 0):
            raise ValueError("A width or lifetime is too small for this header format.")

        width = int(round(self.channel_width * 100000))
        if not 1 <= width <= 9999:
            raise ValueError("The channel width does not fit the PLEPS header.")
        if not (0 <= self.start_ch <= self.stop_ch):
            raise ValueError("Invalid fit channel range.")
        if self.stop_ch <= 9999:
            channel_fields = "%4d%4d" % (self.start_ch, self.stop_ch)
        else:
            # High-channel HZDR headers separate the two channel fields.
            channel_fields = "%5d %5d" % (self.start_ch, self.stop_ch)

        def parameter_row(values, weight_row=False):
            values = np.pad(values, (0, 7 - len(values)), mode='constant')
            if weight_row:
                return ''.join(('  ' if value >= 10 else '   ') + '%.5f' % value
                               for value in values) + '\n'
            return ''.join('%10.5f' % value for value in values) + '\n'

        with open(name, 'w') as header:
            header.write("99   11800%s\n" % self.name)
            header.write("  %-3d  %d    %d    670     1     1\n" % (
                width, int(round(self.result_t0)) * 10, int(round(self.result_bg)) * 10
            ))
            header.write(" FILE   : %s\n" % self.spec_file)
            header.write(" SAMPLE : %s\n" % self.name)
            header.write(" Date   : %s\n" % date.today().isoformat())
            header.write(" E (keV): %s\n" % self.energy)
            header.write(" TEMP   : NAN \n")
            header.write(" COMMENT: MD \n")
            header.write("001%s%d%d0100   0   0   0   0\n" % (
                channel_fields, len(weights), len(lifetimes)
            ))
            header.write(parameter_row(fwhms))
            header.write(parameter_row(weights, weight_row=True))
            header.write(parameter_row(shifts))
            header.write(parameter_row(lifetimes))
            header.write("   0.0       0.0       0.0       0.0       0.00000   0.00000   0.00000")

    def save(self, name=None, path=None):
        """Saves the complete fit data"""
        if name == None:
            name = self.name + '_' + str(self.energy) + '.txt'
        if path != None:
            name = path + name
            
        data = ("Spectrum: \n"+
                "-------------\n" +
                "File: " + self.spec_file + "\n" +
                "Sample: " + self.name + "\n" +
                "Energy (keV): " + str(self.energy) +
                "\n\n" +
                "Fit settings:\n" +
                "-------------\n" +
                self.settings +
                "\n\n" +
                self.results)
        
        file = open(name, "w+")
        file.write(data)
              

class fit_plot:
    """Creates the plot for a pleps fit object"""
    def __init__(self, fit):
        self.spect = fit.spect
        self.channels = np.arange(0, len(self.spect), 1)
        self.fit_channels = fit.channels
        self._fit_channels = fit.channels
        self.residuals = fit.residuals
        self.ch_width = fit.channel_width
        self.model = fit.model
        self.full_model = fit.full_model
        self.fit_data = fit.fit_data
        self.label_data = 'Data: ' + str(fit.name) + r' ($E_{imp} = $' + str(fit.energy) + ' keV)'
        self.bg = np.round(fit.result_bg, decimals =2)
        self.lifetimes = np.round(fit.result_lifetimes, decimals=2 )
        self.err_lifetimes = np.round(fit.fit_err_lt, decimals=2 )
        self.int = np.round(fit.result_intensities, decimals=2 )
        self.err_int = np.round(fit.fit_err_int, decimals=2 )
        self.chi2 = np.round(fit.chi2, decimals = 4)
        self.taum = np.round(fit.result_mean_lifetime, decimals=2)
        self.err_taum = np.round(fit.fit_err_mean_lifetime, decimals=2)
        self.bg_fixed = fit.fix_bg
        self.t0 = fit.result_t0
        self.name = fit.name
        self.energy = fit.energy
        self.fit = fit.complete_fit
        self.start_ch = fit.start_ch
        self.stop_ch = fit.stop_ch
        self.irf_fwhms = fit.result_irf_fwhms
        self.irf_amps = fit.result_irf_amps
        self.irf_shifts = fit.result_irf_shifts

    def __plot_irf(self, ax, calibrate):
        """Overlay the fitted area-weighted Gaussians, scaled as in the V3 plot."""
        ps_per_channel = self.ch_width * 1000
        times = self.channels * 1000 if calibrate else (self.channels - self.t0) * ps_per_channel
        sigmas = self.irf_fwhms / (2 * np.sqrt(2 * np.log(2)))
        total = np.zeros_like(times, dtype=float)
        scale = np.max(self.spect) * ps_per_channel / np.sqrt(2 * np.pi)
        for i, (sigma, amp, shift) in enumerate(zip(sigmas, self.irf_amps, self.irf_shifts), 1):
            gaussian = scale * (amp / 100) / sigma * np.exp(-0.5 * ((times - shift) / sigma)**2)
            total += gaussian
            label = 'IRF %d: %.1f ps FWHM | %.1f %% | shift %.1f ps' % (
                i, self.irf_fwhms[i - 1], amp, shift
            )
            ax.plot(self.channels, gaussian, ':', linewidth=0.8, label=label)
        ax.plot(self.channels, total, '--', color='grey', linewidth=0.8,
                label='Resolution function (scaled)')

    def __calibrate_channels(self):
        """Calibrates the channel number with the channel width"""
        self.channels = (self.channels-self.t0)*self.ch_width
        self.fit_channels = (self.fit_channels-self.t0)*self.ch_width
        self.chrange = [(i-self.t0) * self.ch_width for i in self.chrange]
        self.model_ch = (self.model_ch-self.t0)*self.ch_width
        
    
    def show(self, chrange=None, components=True, legend=True, calibrate=False, grid=False,
             irf_components=False):
        """Show the fit, optionally with lifetime components and the resolution function."""
        self.channels = np.arange(len(self.spect))
        self.fit_channels = self._fit_channels
        xlabel = 'channel (' + str(np.round(self.ch_width*1000, decimals = 2)) + ' ps/channel)'
        ylabel = 'counts/channel'
        
        self.chrange = chrange
        
        if self.chrange == None:
            self.chrange = [0, len(self.spect)]
            
        self.model_ch = np.arange(self.start_ch, self.stop_ch, 1)
            
        if calibrate == True:
            self.__calibrate_channels()
            xlabel = 'time (ns)'
            ylabel = 'counts/channel \n (' + str(np.round(self.ch_width*1000, decimals = 2)) + ' ps/channel)'
            
        
        self.fig = plt.figure()
        spec = gridspec.GridSpec(ncols=1, nrows=2, height_ratios=[3, 1])
        self.fig.subplots_adjust(hspace=0.2)
        
        #data and fit
        ax1 = self.fig.add_subplot(spec[0])
        ax1.plot(self.channels, self.spect, 'o', color="royalblue", markersize=1, label=self.label_data)
        ax1.plot(self.fit_channels, self.fit_data, 'o', color="lime", markersize=1)
        label = r'fit: $\chi^2 = $ %s | $\tau_{mean} = (%s \pm %s$) ps' % (
            self.chi2, self.taum, self.err_taum
        )
        ax1.plot(self.model_ch, self.fit, 'black', label = label)
        
                
        #lifetime components
        pm = u"\u00B1"
        if components == True:
            for i, component in enumerate(self.full_model[:-2]):
                label = r'$\tau_{%s} = (%s %s %s)$ps | '%(i+1, self.lifetimes[i], pm, self.err_lifetimes[i])
                label += r'$I_{%s} = (%s %s %s)$%%'%(i+1, self.int[i], pm, self.err_int[i])
                
                ax1.plot(self.channels, component, "--",linewidth=0.8, label=label)
        
            #background
            label= 'background = %s counts '%(self.bg)
            if self.bg_fixed == True:
                label += '(fixed)'
            
            ax1.plot(self.channels, self.full_model[-2], ":",linewidth=0.8, label=label)
        
        if irf_components:
            self.__plot_irf(ax1, calibrate)

        ax1.set_ylim([1, 2*max(self.spect)])
        
        #legend
        if legend == True:
            ax1.legend(prop={'size': 6}, loc=1)
            
        #grid
        if grid == True:
            ax1.yaxis.grid(True)
        
        
        ax1.set_yscale('log')
        ax1.set_ylabel(ylabel)
        
        
        ax2 = self.fig.add_subplot(spec[1],sharex=ax1)
        ax2.plot(self.fit_channels, self.residuals,'o', color='orange', markersize=1)
        
        ax2.set_yticks([-5., 0., 5.], minor=False)
        ax2.set_yticks([-2.5, 2.5], minor=True)
        ax2.yaxis.grid(True, which='major')
        ax2.yaxis.grid(True, which='minor', linestyle='--')
        ax2.set_ylim([-1*max(abs(self.residuals))-1,max(abs(self.residuals))+1])
        
        ax2.set_xlabel(xlabel)
        ax2.set_ylabel('residuals')
        
        ax2.set_xlim(self.chrange)
        
        plt.show()
        
    def save(self, name=None, path=None):
        """Saves the plot figure"""
        if name == None:
            name = self.name + '_' + str(self.energy) + '.pdf'
        if path != None:
            name = path + name
        self.fig.savefig(name)
                
        
class multiplot:
    """Plots all spectra inside a certain folder"""
    def __init__(self, path, file_end='.dat'):
        self.path = path
        self.file_end = file_end
        self.__create_file_list()
        self.__set_colormap()

        
        
    def __create_file_list(self):
        """Creates a list of all files within the path"""
            
        self.files = []
        for i, file in enumerate(os.listdir(self.path)):
            if file[-len(self.file_end):] == self.file_end:
                self.files.append(file)
        self.files = sorted(self.files)
                
    def __set_colormap(self):
        """Creates a colormap"""
        self.cmap = ['blue', 'red', 'black', 'green', 'orange', 'grey', 'yellowgreen', 'deepskyblue', 'purple', 'lime', 'magenta']
        
        self.cmap = self.cmap*20
                
    def show(self, peak=None, chrange=None, normalize=False):
        """Extraxcts the data from the files and plots them"""
        
        self.fig = plt.figure()
        
        for i, file in enumerate(self.files):
            c=i
            with open(self.path + file, 'r') as file:
                file_contents = file.readlines()
            for i, line in enumerate(file_contents):
                if "Daten" in line:
                    data = np.array(file_contents[i+1:len(file_contents)+1])
                    data = np.array(list(map(int, data)))
                    data = data[::-1]
            for i, line in enumerate(file_contents):
                if "Eingestellter Wert" in line:
                    energy = file_contents[i][20:-1]
            for i, line in enumerate(file_contents):
                if "Probe" in line:
                    sample = file_contents[i+1][6:-1]
                    
            label = sample + ' (' + str(energy) + ' keV)'
            
            if peak != None:
                data = np.roll(data, peak - np.argmax(data))
                
            if normalize == True:
                data = data/sum(data)

                    
            plt.plot(data, 'o', markersize = 0, linestyle='-', label=label, color=self.cmap[c])
        
        if chrange != None:
            plt.xlim([chrange[0],chrange[1]])
        
        plt.yscale('log')
        plt.xlabel('channel')
        
        if normalize == True:
            plt.ylabel('norm. counts / channel')
        else:
            plt.ylabel('counts / channel')
            
        plt.legend(prop={'size': 8}, loc = 'upper right')
        plt.show()
    
    def save(self, name=None, path=None):
        """Saves the plot figure"""
        if name == None:
            name = 'multiplot.pdf'
        if path != None:
            name = path + name
        self.fig.savefig(name)
        
            
class results_plot:
    """Plots all fit results inside a certain folder"""
    def __init__(self, path, file_end='.txt'):
        self.path = path
        self.file_end = file_end
        self.__create_file_list() 
        self.__extract_data()
        self.__set_colormap()
        self.__set_names()
        
         
    
    def __create_file_list(self):
        """Creates a list of all files within the path"""
            
        self.files = []
        for i, file in enumerate(os.listdir(self.path)):
            if file[-len(self.file_end):] == self.file_end:
                self.files.append(file)
                
        self.files = sorted(self.files)
                
    def __extract_data(self):
        """Opens all files and extracs the data"""
        
        self.samples = []
        self.energies = []
        self.lifetimes = []
        self.lifetime_errs = []
        self.intensities = []
        self.intensity_errs = []
        
        
        for i, file in enumerate(self.files):
            
            with open(self.path + file, 'r') as file: 
                file_contents = file.readlines()
            for i, line in enumerate(file_contents):
                if "Sample" in line:
                    sample = file_contents[i][8:-1]
                    self.samples.append(sample)
            for i, line in enumerate(file_contents):
                if "Energy" in line:
                    energy = file_contents[i][14:-1]
                    self.energies.append(float(energy))
            for i, line in enumerate(file_contents):
                if "Lifetimes" in line:
                    lifetimes = file_contents[i][16:-1]
                    lifetimes = lifetimes.replace('[', '').replace(']', '')
                    lifetimes = [float(i) for i in lifetimes.split(', ')]
                    self.lifetimes.append(lifetimes)
            for i, line in enumerate(file_contents):
                if "Errors (ps)" in line:
                    lt_errs = file_contents[i][13:-1]
                    lt_errs = lt_errs.replace('[', '').replace(']', '')
                    lt_errs = [float(i) for i in lt_errs.split(', ')]
                    self.lifetime_errs.append(lt_errs)
            for i, line in enumerate(file_contents):
                if "Intensities" in line:
                    intensities = file_contents[i][17:-1]
                    intensities = intensities.replace('[', '').replace(']', '')
                    intensities = [float(i) for i in intensities.split(', ')]
                    self.intensities.append(intensities)
            for i, line in enumerate(file_contents):
                if "Errors (%)" in line:
                    int_errs = file_contents[i][12:-1]
                    int_errs = int_errs.replace('[', '').replace(']', '')
                    int_errs = [float(i) for i in int_errs.split(', ')]
                    self.intensity_errs.append(int_errs)    

    def __set_colormap(self):
        """Creates a colormap and symbols for the plot"""
        self.cmap = ['black', 'red', 'blue', 'green', 'orange', 'magenta']
        self.cmap = self.cmap*20
        
        self.symbols = ['x', 'o', 'v', 's', '*', '^']
        self.symbols = self.symbols*20
        
    def __set_names(self):
        """Combines sample names and energies to create a name for the x-axis"""
        self.names =['' for xi in range(len(self.samples))]
        for i in range(len(self.samples)):
            self.names[i] = self.samples[i] + '_' + str(self.energies[i])
                
    def show(self, components=None, energyplot=False):
        """Plots the extracted data"""
        
        if components == None:
            components = np.arange(0, 10, 1)
        else:
            components = np.array(components)
            components -= 1
            
        
        self.fig = plt.figure()
        spec = gridspec.GridSpec(ncols=1, nrows=2, height_ratios=[1, 1])
        self.fig.subplots_adjust(hspace=0.1)
        
        if energyplot == False:
            xaxis = self.names
            xaxis_err = np.arange(0, len(self.names), 1)
        else:
            xaxis = self.energies
            xaxis_err = self.energies
        
        
        #plot lifetimes
        ax1 = self.fig.add_subplot(spec[0])
        ax1.set_ylabel('lifetime (ps)')
        ax1.set_xticklabels([])
        ax1.yaxis.grid()
        

        for i in range(len(xaxis)):
            
            for j in range(len(self.lifetimes[i])):
                
                if j in components:
                    ax1.plot(xaxis[i], self.lifetimes[i][j], 
                             linewidth=0, color=self.cmap[j],
                             marker=self.symbols[j])
                    ax1.errorbar(xaxis_err[i], self.lifetimes[i][j],
                                 yerr=self.lifetime_errs[i][j],
                                 color=self.cmap[j], linestyle="",
                                 linewidth=0.5, capsize=3, capthick=0.5)

        
        #plot intensities 
        ax2 = self.fig.add_subplot(spec[1])#,sharex=ax1)
        ax2.set_ylabel('intensity (%)')
        ax2.yaxis.grid()
        
        if energyplot == False:
            ax2.set_xticklabels(self.names, rotation=45)
        else:
            ax2.set_xlabel('energy (keV)')

        for i in range(len(xaxis)):
            
            for j in range(len(self.lifetimes[i])):
                
                if j in components:
                    ax2.plot(xaxis[i], self.intensities[i][j], 
                             linewidth=0, color=self.cmap[j],
                             marker=self.symbols[j])
                    
                    ax2.errorbar(xaxis_err[i], self.intensities[i][j],
                                 yerr=self.intensity_errs[i][j],
                                 color=self.cmap[j], linestyle="",
                                 linewidth=0.5, capsize=3, capthick=0.5)
                    
        plt.show()

    def save(self, name=None, path=None):
        """Saves the plot figure"""
        if name == None:
            name = 'results.pdf'
        if path != None:
            name = path + name
        self.fig.savefig(name, bbox_inches="tight")
        
    def calc_mean_lifetimes(self, components=None):
        """Calculates the mean lifetime of given compoments"""
        
        if components == None:
            components = np.arange(0, 10, 1)
        else:
            components = np.array(components)
            components -= 1          
        
        mean_lifetimes = []
        
        for i, lt in enumerate(self.lifetimes):
            product = []
            intensities = []
            for j in range(len(lt)):
                
                if j in components:
                    product.append(lt[j]*self.intensities[i][j])
                    intensities.append(self.intensities[i][j])                  
                    
            mean_lifetimes.append(sum(product)/sum(intensities))    
        
        return mean_lifetimes
            
class makhov:
    """Plots all fit results inside a certain folder \n
    --> layers in µm, parameters m, n and A, densities of layers, energies in keV """
    def __init__(self, layers, m, n, A, densities, energies):        
        self.layers = layers
        self.m = m
        self.n = n
        self.A = A
        self.roh = densities
        self.energies = energies
        self.profiles = []
        self.__calc_borders()
        self.__create_z_vector() 
        self.__calc_profiles() 
        
    def __create_z_vector(self):
        """creates a z vector for the implantation range"""
        """channel_correction to compensate unit missmach of z_range and ch_width"""
        self.z_range = sum(self.layers)
        self.ch_width = self.z_range/10000
        self.z = np.arange(0, self.z_range, self.ch_width, float)
        self.channel_correction = self.z_range/self.ch_width/1000
        
    def __calc_z_mean(self, A, roh, energy, n):
        """calculates the mean implantation depth"""
        return np.array(A/roh*energy**n/100)

    def __calc_z_0(self, z_mean, m):
        """calculates the parameter z_0"""
        return np.array(z_mean/gamma(1/m + 1))

    def __calc_makhovian(self, z, m, z_0):
        """calculates the Makhovian profile for a given range z and the parameters m and z_0"""
        P = m*(z*1000)**(m-1)/(z_0*1000)**m*np.exp(-(z/z_0)**m)
        return np.array(P)
    
    def __calc_profiles(self):
        """calculates the Makhovian profiles for each energy and layer"""
        
        self.layer_annihilation = []
        
        for e, energy in enumerate(self.energies):
    
            z_mean = self.__calc_z_mean(self.A, self.roh, energy, self.n)
            
            z_0 = self.__calc_z_0(z_mean, self.m)
            
            # calculate the full profile for each layer
            P = []
            for i, z_0_i in enumerate(z_0):
                P.append(self.__calc_makhovian(self.z, self.m[i], z_0_i))

                    
            
            # calculate the annihilation probability 
            # and the layer correction for each profile
            
            for i, profile in enumerate(P):
                if self.z_range == self.layers[0]:
                    profile = P
                    j = int(self.layers[0]/self.ch_width)
                    layer_corr = np.array([1.])
                    annihilation_probability = [1]
                    break
            
                if i == 0:
                    j = int(self.layers[0]/self.ch_width)
                    layer_corr = np.array([1.])
                    annihilation_probability = np.array(self.z_range*sum(profile[0:j])/self.channel_correction)
                else:
                    j = int(sum(self.layers[0:i])/self.ch_width)
                    k = int(sum(self.layers[0:i+1])/self.ch_width)
                    annihilation_probability = np.vstack((annihilation_probability, 0))
                    layer_corr_new = (1-sum(annihilation_probability))/(self.z_range*sum(profile[j:])/self.channel_correction)
                    layer_corr = np.vstack((layer_corr, layer_corr_new))
                    annihilation_probability[i] = layer_corr_new*self.z_range*sum(profile[j:k])/self.channel_correction
                    

                
            P = P*layer_corr

            # remove NAN values form array
            NANs = np.isnan(P)
            P[NANs] = 0
            
            #put profiles of different layers together
            if self.z_range == self.layers[0]:
                P_complete = np.array(P[0][:])
            else:
                for i, layer in enumerate(self.layers):                    
                    if i == 0:
                        j=int(layer/self.ch_width)
                        P_complete = P[i][0:j]
                    else:
                        j = int(sum(self.layers[0:i])/self.ch_width)
                        k = int(sum(self.layers[0:i+1])/self.ch_width)
                        P_complete = np.hstack((P_complete, P[i][j:k]))
                
            
            self.profiles.append(P_complete)
            self.layer_annihilation.append(annihilation_probability)            
            
    
    def __calc_borders(self):
        """calculate borders from layers"""
        
        self.borders = [0]
        for i, layer in enumerate(self.layers):
            self.borders.append(layer + self.borders[-1])
            
    def __calc_quantile(self, quantile):
        """calculcates the z value for a given quuantile of annihilation probability for each profile"""
        depth = []
        for i, p in enumerate(self.profiles):
            integral = 0
            overall = sum(p)
            for j, value in enumerate(p):
                integral += value

                if integral/overall >= quantile:
                    depth.append(self.z[j])                    
                    break
        
        return depth

                

    
    def show_profiles(self):
        """plots the Makhov profiles"""
                
        
        self.fig_profiles = plt.figure()
        
        plt.xlabel('depth (µm)')
        plt.ylabel('$P(z)$')

        plt.xlim([0.0,self.z_range])
        
        #generate labels
        labels=[]
        for i, ap in enumerate(self.layer_annihilation):
            label = str(self.energies[i]) + ' keV: | ' 
            la=''
            for j, element in enumerate(ap):
                la += str(round(float(element)*100,2)) + ' | '
            label += la         
            labels.append(label)
        
        #plot profiles
        for i, p in enumerate(self.profiles):
            plt.plot(self.z, p, label=labels[i])

       
        #plot borders
        for i, b in enumerate(self.borders):
            plt.axvline(x=b, color="black", linewidth=0.5)
        
        #legend
        if len(self.layers) > 1:
            plt.legend(prop={'size': 8}, title='layer annihilation (%)')
            
        plt.show()
   
    def show_quantiles(self, quantiles=[0.10, 0.5, 0.90], style=1, markers='o', linestyle='--', show_layers=True, text=True):
        """plots the annihilation depths of given quantiles"""      
           
        quantiles = np.sort(quantiles)
        
        depths = []
        for i, q in enumerate(quantiles):
            depths.append(self.__calc_quantile(q))
            
        self.fig_quantiles = plt.figure()
        
        # special plot 'errorbar-style' for 3 quantiles only
        if style == 1 and len(quantiles) == 3:
            
            data = np.array(depths[1])
            low = data - np.array(depths[0])
            high = np.array(depths[-1]) - data

            plt.errorbar(self.energies, data, yerr=[low, high], fmt=markers, linestyle=linestyle, color='red')
         
        else:
            for i, q in enumerate(quantiles):
                plt.plot(self.energies, depths[i], color='black')
        
        #plot text        
        if text == True:
                x = int(len(self.energies)*0.75)
                delta_x = max(self.energies)*0.1
                delta_y = max(depths[-1])*0.05
                for i, q in enumerate(quantiles):
                    text = str(q*100)+' %'
                    plt.text(self.energies[x]-delta_x, depths[i][x]+delta_y, text)
            
         
        #plot borders
        if show_layers == True:
            for i, b in enumerate(self.borders):
                plt.axhline(y=b, color="black", linewidth=0.5)
                
        plt.ylim([0.0, max(depths[-1])])
        plt.xlim([0, max(self.energies)])
            
        plt.ylabel('depth (µm)')
        plt.xlabel('energy (keV)')
        
        plt.show()

            
        
                    
            
            
            
            


