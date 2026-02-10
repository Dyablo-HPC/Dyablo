#pragma once

#include "utils/units/Units.h"

namespace dyablo {

namespace{

    using Volume_over_time = decltype( Units::code_units().getUnit<Units::Volume>()/Units::code_units().getUnit<Units::Time>() );
    using Joule_Volume_over_time = decltype( Units::code_units().getUnit<Units::Energy>() * Units::code_units().getUnit<Units::Volume>() / Units::code_units().getUnit<Units::Time>() );
    using Joule_Volume_over_time_Temperature = decltype( Units::code_units().getUnit<Units::Energy>() * Units::code_units().getUnit<Units::Volume>() / Units::code_units().getUnit<Units::Time>() / Units::code_units().getUnit<Units::Temperature>() );
    using EnergyUnit = dyablo::Units::Energy;

    // Collisional ionisation rate in cm^{3}.s^{-1} (Maselli et al. 2003)
    KOKKOS_INLINE_FUNCTION
    real_t gamma_h0(const real_t temp)
    {
        real_t res = 5.85e-11;
        res *= sqrt(temp);
        res *= 1.0 / (1.0 + sqrt(temp / 1.e5));
        res *= exp(-157809.1 / temp);

        // Convert to m^{3}.s^{-1}
        res *= 1e-6;
        return res;
    }

    KOKKOS_INLINE_FUNCTION
    // Recombination rate from in cm^{3}.s^{-1} (Hui & Gnedin 1997). Valid between 3 and 1e9 K
    real_t get_alpha_a(const real_t temp)
    {
        const real_t lambda = 315614.0 / temp;
        real_t alpha_ah = 1.269e-13;
        alpha_ah *= pow(lambda, 1.503);
        alpha_ah /= pow(1.0 + pow(lambda / 0.522, 0.47), 1.923);

        // Convert to m^{3}.s^{-1}
        alpha_ah *= 1e-6;

        return alpha_ah;
    }

    KOKKOS_INLINE_FUNCTION
    real_t get_alpha_a_cu_comoving(const real_t temperature, Volume_over_time code_volume_over_time, const real_t aexp)
    {
        auto alpha_physical_u = get_alpha_a(temperature) * Units::m3() / Units::s();
        real_t alpha_physical = alpha_physical_u.convert_to( code_volume_over_time );
        real_t alpha  = Units::physical_to_supercomoving<Volume_over_time>(alpha_physical, aexp);
        return alpha;
    }

    KOKKOS_INLINE_FUNCTION
    real_t get_alpha_a_cu(const real_t temperature, Volume_over_time code_volume_over_time, const real_t aexp)
    {
        auto alpha_physical_u = get_alpha_a(temperature) * Units::m3() / Units::s();
        real_t alpha_physical = alpha_physical_u.convert_to( code_volume_over_time );
        return alpha_physical;
    }

    KOKKOS_INLINE_FUNCTION
    // Recombination rate from in cm^{3}.s^{-1} (Hui & Gnedin 1997). Valid between 3 and 1e9 K
    real_t get_alpha_b(const real_t temp)
    {
        const real_t lambda = 315614.0 / temp;

        real_t alpha_bh = 2.753e-14;
        alpha_bh *= pow(lambda, 1.5);
        alpha_bh /= pow(1.0 + pow(lambda / 2.74, 0.407), 2.242);

        // Convert to m^{3}.s^{-1}
        alpha_bh *= 1e-6;

        return alpha_bh;
    }

    KOKKOS_INLINE_FUNCTION
    real_t get_alpha_b_cu_comoving(const real_t temperature, Volume_over_time code_volume_over_time, const real_t aexp)
    {
        auto alphab_physical_u = get_alpha_b(temperature) * Units::m3() / Units::s();
        real_t alphab_physical = alphab_physical_u.convert_to( code_volume_over_time );
        real_t alphab = Units::physical_to_supercomoving<Volume_over_time>(alphab_physical, aexp);
        return alphab;
    }

    KOKKOS_INLINE_FUNCTION
    real_t get_alpha_b_cu(const real_t temperature, Volume_over_time code_volume_over_time, const real_t aexp)
    {
        auto alphab_physical_u = get_alpha_b(temperature) * Units::m3() / Units::s();
        real_t alphab_physical = alphab_physical_u.convert_to( code_volume_over_time );
        return alphab_physical;
    }

    // HI collisional ionisation coefficient in cm^{3}.s^{-1}.K^{3/2} (Hui & Gnedin 1997). Valid between 1e4 and 1e9 K
    KOKKOS_INLINE_FUNCTION
    real_t get_beta(const real_t temp)
    {
        const real_t lambda = 2.0 * 157807.0 / temp;
 
        real_t beta_h = 21.11 * pow(temp, -3.0 / 2.0) * exp(-lambda / 2.0) * pow(lambda, -1.089);
        beta_h /= pow(1.0 + pow(lambda / 0.354, 0.874), 1.01);

        // Convert to m^{3}.s^{-1}
        beta_h *= 1e-6;

        return beta_h;
    }

    KOKKOS_INLINE_FUNCTION
    real_t get_beta_cu_comoving(const real_t temp, Volume_over_time code_volume_over_time, const real_t aexp)
    {
        auto beta_physical_u = get_beta(temp) * Units::m3() / Units::s();
        real_t beta_physical   = beta_physical_u.convert_to( code_volume_over_time );
        real_t beta = Units::physical_to_supercomoving<Volume_over_time>(beta_physical, aexp);
        return beta;
    }

    KOKKOS_INLINE_FUNCTION
    real_t get_beta_cu(const real_t temp, Volume_over_time code_volume_over_time, const real_t aexp)
    {
        auto beta_physical_u = get_beta(temp) * Units::m3() / Units::s();
        real_t beta_physical   = beta_physical_u.convert_to( code_volume_over_time );
        return beta_physical;
    }

    // HII recombination cooling rate in erg.cm^{3}.s^{-1} (Hui & Gnedin 1997)
    KOKKOS_INLINE_FUNCTION
    real_t recombination_cooling_rate_ah(const real_t temp)
    {
        const real_t lambda = 2.0 * 157807.0 / temp;
        real_t res = 1.778e-29 * pow(lambda, 1.965);
        res /= pow(1.0 + pow(lambda / 0.541, 0.502), 2.697);

        // Convert to J.m^{3}.s^{-1}
        res *= 1e-13;
        return res;
    }

    // Collisional ionisation cooling in erg.cm^{3}.s^{-1} (Maselli et al. 2003)
    KOKKOS_INLINE_FUNCTION
    real_t ksi_h0(const real_t temp)
    {
        const real_t t0 = sqrt(temp);
        const real_t t1 = 0.0031622776601683; // = 1/sqrt(10^5)
        real_t res = 1.27e-21 * t0 / (1.0 + t0 * t1);

        res *= exp(-157809.1 / temp);

        // Convert to J.m^{3}.s^{-1}
        res *= 1e-13;
        return res;
    }

    KOKKOS_INLINE_FUNCTION
    real_t dksidT_h0(const real_t temp)
    {
        const real_t t0 = sqrt(temp); 
        const real_t t1 = 0.0031622776601683; // = 1/sqrt(10^5)
        const real_t f = 1.0 + t1 * t0;
        const real_t hf = 0.5 / f;

        real_t res = (hf + 157809.1 / temp);
        res *= ksi_h0(temp) / temp; // In SI at this point

        return res;
    }

    KOKKOS_INLINE_FUNCTION
    real_t ksi_h0_cu_comoving(const real_t temperature, Joule_Volume_over_time code_joule_volume_over_time, const real_t aexp)
    {
        auto ksi_h0_u = ksi_h0(temperature) * Units::J() * Units::m3() / Units::s();
        real_t ksi_h0_physical = ksi_h0_u.convert_to( code_joule_volume_over_time );
        real_t ksi_h0 = Units::physical_to_supercomoving<Joule_Volume_over_time>(ksi_h0_physical, aexp);
        return ksi_h0;
    }

    KOKKOS_INLINE_FUNCTION
    real_t ksi_h0_cu(const real_t temperature, Joule_Volume_over_time code_joule_volume_over_time, const real_t aexp)
    {
        auto ksi_h0_u = ksi_h0(temperature) * Units::J() * Units::m3() / Units::s();
        real_t ksi_h0_physical = ksi_h0_u.convert_to( code_joule_volume_over_time );
        return ksi_h0_physical;
    }

    KOKKOS_INLINE_FUNCTION
    real_t gradT_ksi_h0_cu(const real_t temperature, Joule_Volume_over_time_Temperature code_joule_volume_over_time_temperature, const real_t aexp)
    {
        auto ksi_h0_u = dksidT_h0(temperature) * Units::J() * Units::m3() / Units::s() / Units::K();
        real_t ksi_h0_physical = ksi_h0_u.convert_to( code_joule_volume_over_time_temperature );
        return ksi_h0_physical;
    }

    // Collisional ionisation cooling for HeI, in erg.cm^{3}.s^{-1} (Maselli et al. 2003)
    KOKKOS_INLINE_FUNCTION
    real_t ksi_heI(const real_t temp)
    {
        const real_t t0 = sqrt(temp);
        const real_t t1 = 0.0031622776601683; // = 1/sqrt(10^5)
        real_t res = 9.38e-22 * t0 / (1.0 + t0 * t1);

        res *= exp(-285335.4 / temp);

        // Convert to J.m^{3}.s^{-1}
        res *= 1e-13;
        return res;
    }

    KOKKOS_INLINE_FUNCTION
    real_t dksidT_heI(const real_t temp)
    {
        const real_t t0 = sqrt(temp); 
        const real_t t1 = 0.0031622776601683; // = 1/sqrt(10^5)
        const real_t f = 1.0 + t1 * t0;
        const real_t hf = 0.5 / f;

        real_t res = (hf + 285335.4 / temp);
        res *= ksi_h0(temp) / temp; // In SI at this point

        return res;
    }

    KOKKOS_INLINE_FUNCTION
    real_t ksi_heI_cu(const real_t temperature, Joule_Volume_over_time code_joule_volume_over_time, const real_t aexp)
    {
        auto ksi_heI_u = ksi_heI(temperature) * Units::J() * Units::m3() / Units::s();
        real_t ksi_heI_physical = ksi_heI_u.convert_to( code_joule_volume_over_time );
        return ksi_heI_physical;
    }

    KOKKOS_INLINE_FUNCTION
    real_t gradT_ksi_heI_cu(const real_t temperature, Joule_Volume_over_time_Temperature code_joule_volume_over_time_temperature, const real_t aexp)
    {
        auto ksi_heI_u = dksidT_heI(temperature) * Units::J() * Units::m3() / Units::s() / Units::K();
        real_t ksi_heI_physical = ksi_heI_u.convert_to( code_joule_volume_over_time_temperature );
        return ksi_heI_physical;
    }

    // Recombination cooling for H0 in erg.cm^{3}.s^{-1} (Maselli et al. 2003)
    // Case A or B or total ?
    KOKKOS_INLINE_FUNCTION
    real_t eta_h0(const real_t temp)
    {
        real_t res = 8.7e-27 * sqrt(temp) * pow(temp / 1.e3, -0.2) / (1.0 + pow(temp / 1.e6, 0.7));

        // Convert to J.m^{3}.s^{-1}
        res *= 1e-13;
        return res;
    }

     KOKKOS_INLINE_FUNCTION
    real_t detadT_h0(const real_t temp)
    {
        real_t t1 = 1.e6; 
        real_t res = -0.4 + 1.0/(1.42857 + 1.42857*std::pow(temp/t1, 0.7));
        res *= eta_h0(temp) / temp; // In SI at this point 

        return res;
    }

    // Recombination cooling for H0 in erg.cm^{3}.s^{-1} (Hui & Gnedin 1997)
    // Case A or B or total ?
    KOKKOS_INLINE_FUNCTION
    real_t eta_h0_ramses(const real_t temp)
    {
        const real_t lambda = 315614.0 / temp;
        real_t f = 1.0 + std::pow(lambda/0.541, 0.502);
        real_t res = 1.778e-29 * std::pow(lambda, 1.965) / std::pow(f, 2.697) * temp;

        // Convert to J.m^{3}.s^{-1}
        res *= 1e-13;
        return res;
    }

     KOKKOS_INLINE_FUNCTION
    real_t detadT_h0_ramses(const real_t temp)
    {
        const real_t lambda = 315614.0 / temp;
        real_t f = 1.0 + std::pow(lambda/0.541, 0.502);

        real_t res = -0.965 + 1.35389 * (f - 1.0)/f; 
        res *= eta_h0(temp) / temp;// In SI at this point 

        return res;
    }

    KOKKOS_INLINE_FUNCTION
    real_t eta_h0_cu_comoving(const real_t temperature, Joule_Volume_over_time code_joule_volume_over_time, const real_t aexp)
    {
        auto eta_h0_u = eta_h0(temperature) * Units::J() * Units::m3() / Units::s();
        real_t eta_h0_physical = eta_h0_u.convert_to( code_joule_volume_over_time );
        real_t eta_h0  = Units::physical_to_supercomoving<Joule_Volume_over_time>(eta_h0_physical, aexp);
        return eta_h0;
    }

    KOKKOS_INLINE_FUNCTION
    real_t eta_h0_cu(const real_t temperature, Joule_Volume_over_time code_joule_volume_over_time, const real_t aexp)
    {
        auto eta_h0_u = eta_h0(temperature) * Units::J() * Units::m3() / Units::s();
        real_t eta_h0_physical = eta_h0_u.convert_to( code_joule_volume_over_time );
        return eta_h0_physical;
    }


    KOKKOS_INLINE_FUNCTION
    real_t gradT_eta_h0_cu(const real_t temperature, Joule_Volume_over_time_Temperature code_joule_volume_over_time_temperature, const real_t aexp)
    {
        auto eta_h0_u = detadT_h0(temperature) * Units::J() * Units::m3() / Units::s() / Units::K();
        real_t eta_h0_physical = eta_h0_u.convert_to( code_joule_volume_over_time_temperature );
        return eta_h0_physical;
    }

    // Collisional exciation cooling for H0 in erg.cm^{3}.s^{-1} (Maselli et al. 2003)
    KOKKOS_INLINE_FUNCTION
    real_t psi_h0(const real_t temp)
    {
        const real_t t0 = sqrt(temp);
        const real_t t1 = 0.0031622776601683; // = 1/sqrt(10^5)
        real_t res = 7.5e-19 / (1.0 + t0 * t1);

        res *= exp(-118348.0 / temp);

        // Convert to J.m^{3}.s^{-1}
        res *= 1e-13;
        return res;
    }

    KOKKOS_INLINE_FUNCTION
    real_t dpsidT_h0(const real_t temp)
    {
        const real_t t0 = sqrt(temp);
        const real_t t1 = 0.0031622776601683; // = 1/sqrt(10^5)
        const real_t f = 1.0 + t1 * t0;

        real_t res = 118348.0/temp - 0.5*t0*t1/f;
        res *= psi_h0(temp) / temp; // In SI at this point

        return res;
    }

    // Collisional exciation cooling for H0 in erg.cm^{3}.s^{-1} (Maselli et al. 2003)
    KOKKOS_INLINE_FUNCTION
    real_t psi_h0_cu_comoving(const real_t temperature, Joule_Volume_over_time code_joule_volume_over_time, real_t aexp)
    {
        auto psi_h0_u = psi_h0(temperature) * Units::J() * Units::m3() / Units::s();
        real_t psi_h0_physical = psi_h0_u.convert_to( code_joule_volume_over_time );
        real_t psi_h0 = Units::physical_to_supercomoving<Joule_Volume_over_time>(psi_h0_physical, aexp);
        return psi_h0;
    }

    KOKKOS_INLINE_FUNCTION
    real_t psi_h0_cu(const real_t temperature, Joule_Volume_over_time code_joule_volume_over_time, real_t aexp)
    {
        auto psi_h0_u = psi_h0(temperature) * Units::J() * Units::m3() / Units::s();
        real_t psi_h0_physical = psi_h0_u.convert_to( code_joule_volume_over_time );
        return psi_h0_physical;
    }


    KOKKOS_INLINE_FUNCTION
    real_t gradT_psi_h0_cu(const real_t temperature, Joule_Volume_over_time_Temperature code_joule_volume_over_time_temperature, real_t aexp)
    {
        auto psi_h0_u = dpsidT_h0(temperature) * Units::J() * Units::m3() / Units::s() / Units::K();
        real_t psi_h0_physical = psi_h0_u.convert_to( code_joule_volume_over_time_temperature );
        return psi_h0_physical;
    }

    // Bremsstrahlung cooling in erg.cm^{3}.s^{-1} (Maselli et al. 2003) WARNING: we
    // took the densities out of the formula so one needs to multiply the result by
    // rho_electrons^2 (in case of pure Hydrogen chemistry)
    KOKKOS_INLINE_FUNCTION
    real_t beta_bremsstrahlung(const real_t temp)
    {
        // Convert to J.m^{3}.s^{-1} using * 1e-13
        return 1.42e-40 * sqrt(temp);
    }

    KOKKOS_INLINE_FUNCTION
    real_t dbetadT_bremsstrahlung(const real_t temp)
    {
        // Convert to J.m^{3}.s^{-1}.K^{-1} using * 1e-13
        return 1.42e-40 * 0.5/sqrt(temp);
    }

    KOKKOS_INLINE_FUNCTION
    real_t beta_bremsstrahlung_cu_comoving(const real_t temperature, Joule_Volume_over_time code_joule_volume_over_time, real_t aexp)
    {
        auto beta_brem_physical_u = beta_bremsstrahlung(temperature) * Units::J() * Units::m3() / Units::s();
        real_t beta_brem_physical = beta_brem_physical_u.convert_to( code_joule_volume_over_time );
        real_t beta_brem = Units::physical_to_supercomoving<Joule_Volume_over_time>(beta_brem_physical, aexp);
        return beta_brem;
    }

    KOKKOS_INLINE_FUNCTION
    real_t beta_bremsstrahlung_cu(const real_t temperature, Joule_Volume_over_time code_joule_volume_over_time, real_t aexp)
    {
        auto beta_brem_physical_u = beta_bremsstrahlung(temperature) * Units::J() * Units::m3() / Units::s();
        real_t beta_brem_physical = beta_brem_physical_u.convert_to( code_joule_volume_over_time );
        return beta_brem_physical;
    }


    KOKKOS_INLINE_FUNCTION
    real_t gradT_beta_bremsstrahlung_cu(const real_t temperature, Joule_Volume_over_time_Temperature code_joule_volume_over_time_temperature, real_t aexp)
    {
        auto beta_brem_physical_u = dbetadT_bremsstrahlung(temperature) * Units::J() * Units::m3() / Units::s() / Units::K();
        real_t beta_brem_physical = beta_brem_physical_u.convert_to( code_joule_volume_over_time_temperature );
        return beta_brem_physical;
    }

    // Compton cooling rate in erg.s^{-1} (Maselli et al. 2003)
    KOKKOS_INLINE_FUNCTION
    real_t omega_compton(const real_t temp, real_t aexp)
    {
        const real_t Ta = 2.727/aexp;
        // Convert to J.s^{-1} using * 1e-7
        return 1.017e-44 * Ta * Ta * Ta * Ta * (temp - Ta);
    }

KOKKOS_INLINE_FUNCTION
    real_t domegadT_compton(const real_t temp, real_t aexp)
    {
        const real_t Ta = 2.727/aexp;
        // Convert to J.s^{-1}.K^{-1} using * 1e-7
        return 1.017e-44 * Ta * Ta * Ta * Ta;
    }


    // Total cooling rate (sum of terms below) in J.m^{3}.s^{-1}
    KOKKOS_INLINE_FUNCTION
    real_t cooling_rate(const real_t temp, const real_t x)
    {
        return (beta_bremsstrahlung(temp) + eta_h0(temp)) * x * x +
            (psi_h0(temp) + ksi_h0(temp)) * (1.0 - x)*(1.0 - x); // It should be x * (1-x) ?
    }

    KOKKOS_INLINE_FUNCTION
    real_t cooling_rate_density(const real_t temp, const real_t nH, const real_t x_n)
    {
        const real_t f1 = (nH * x_n) * (nH * x_n);
        const real_t f2 = (nH * x_n) * nH - f1;

        return (beta_bremsstrahlung(temp) + eta_h0(temp)) * f1 + (psi_h0(temp) + ksi_h0(temp)) * f2;
    }


    KOKKOS_INLINE_FUNCTION
    real_t cooling_rate_density_cu_comoving(const real_t temp, const real_t nH, const real_t x_n, Joule_Volume_over_time code_joule_volume_over_time, const real_t aexp)
    {
        const real_t nh_xnew_square = (nH * x_n) * (nH * x_n);
        const real_t fact = (nH * x_n) * nH - nh_xnew_square;

        return (beta_bremsstrahlung_cu_comoving(temp, code_joule_volume_over_time, aexp) + eta_h0_cu_comoving(temp, code_joule_volume_over_time, aexp)) * nh_xnew_square 
        + (psi_h0_cu_comoving(temp, code_joule_volume_over_time, aexp) + ksi_h0_cu_comoving(temp, code_joule_volume_over_time, aexp)) * fact;
    }


    KOKKOS_INLINE_FUNCTION
    real_t cooling_rate_density_cu_ramses(const real_t temp, const real_t nH, const real_t x_n, Joule_Volume_over_time code_joule_volume_over_time, const real_t aexp)
    {
        const real_t nh_xnew_square = (nH * x_n) * (nH * x_n);
        // const real_t fact = (nH * x_n) * nH - nh_xnew_square;
        const real_t fact = (nH * x_n) * nH * (1.0 - x_n);


        return (beta_bremsstrahlung_cu(temp, code_joule_volume_over_time, aexp) + eta_h0_cu(temp, code_joule_volume_over_time, aexp)) * nh_xnew_square 
        + (psi_h0_cu(temp, code_joule_volume_over_time, aexp) + ksi_h0_cu(temp, code_joule_volume_over_time, aexp)) * fact;
    }

    KOKKOS_INLINE_FUNCTION
    real_t gradT_cooling_rate_density_cu_ramses(const real_t temp, const real_t nH, const real_t x_n, Joule_Volume_over_time_Temperature code_joule_volume_over_time_temperature, const real_t aexp)
    {
        const real_t nh_xnew_square = (nH * x_n) * (nH * x_n);
        // const real_t fact = (nH * x_n) * nH - nh_xnew_square;
        const real_t fact = (nH * x_n) * nH * (1.0 - x_n);


        return (gradT_beta_bremsstrahlung_cu(temp, code_joule_volume_over_time_temperature, aexp) + gradT_eta_h0_cu(temp, code_joule_volume_over_time_temperature, aexp)) * nh_xnew_square 
        + (gradT_psi_h0_cu(temp, code_joule_volume_over_time_temperature, aexp) + gradT_ksi_h0_cu(temp, code_joule_volume_over_time_temperature, aexp)) * fact;
    }

    KOKKOS_INLINE_FUNCTION
    real_t heating_rate(const real_t nH, const real_t x_n, const real_t N, const real_t sigma_n, const real_t sigma_e, const real_t typical_energy)
    {
        const real_t e = (typical_energy*sigma_e - 13.6*sigma_n) * 1.60218e-19;

        // Short time step
        return nH * (1.0 - x_n) * N * e;
    }


    KOKKOS_INLINE_FUNCTION
    real_t heating_rate_cu_comoving(const real_t nH, const real_t x_n, const real_t N, const real_t sigma_n, const real_t sigma_e, const real_t typical_energy, EnergyUnit code_energy, const real_t aexp)
    {
        // real_t base_energy = 13.6 * Units::eV().convert_to(code_energy);
        real_t base_energy_phy = 13.6 * Units::eV().convert_to(code_energy);
        real_t base_energy = Units::physical_to_supercomoving<EnergyUnit>(base_energy_phy, aexp); // is this fine ?

        const real_t e = (typical_energy*sigma_e -  base_energy*sigma_n); 

        // Short time step
        return nH * (1.0 - x_n) * N * e;
    }

    KOKKOS_INLINE_FUNCTION
    real_t heating_rate_cu_ramses(const real_t nH, const real_t x_n, const real_t N, const real_t sigma_n, const real_t sigma_e, const real_t typical_energy, EnergyUnit code_energy, const real_t aexp)
    {
        real_t base_energy = 13.6 * Units::eV().convert_to(code_energy);

        const real_t e = (typical_energy*sigma_e -  base_energy*sigma_n); 

        // Short time step
        return nH * (1.0 - x_n) * N * e;
    }

    // Newton-Raphson solver for cubic polynomial with bounds [0, 1]
    KOKKOS_INLINE_FUNCTION
    real_t solve_3rd_order_polynomial( real_t x, real_t m, real_t n, real_t p, real_t q )
    {
        int nmax = 500;
        real_t error = 1e3;
        real_t tol = 1e-8;

        // Clamp initial guess to [0, 1]
        real_t xold = FMAX(tol, FMIN(1.0, x));
        real_t xnew = xold;
        
        int i = 0;
        while((error > tol) && (i < nmax)){
            real_t f = m*xold*xold*xold + n*xold*xold + p*xold + q;
            real_t df = 3*m*xold*xold + 2*n*xold + p;
            
            // Avoid division by zero
            if(abs(df) < 1e-14){
                xnew = 1.0;
                break;
            }
            
            xnew = xold - f/df;
            
            // Handle NaN
            if(isnan(xnew)){
                xnew = 1.0;
                break;
            }
            
            // Clamp to [0, 1] during iteration
            xnew = FMAX(tol, FMIN(1.0, xnew));
            
            error = abs(xnew - xold);
            xold = xnew;
            i++;
        }

        return xnew;
    }


    KOKKOS_INLINE_FUNCTION
    real_t solve_raphson_newton(const real_t x, const real_t alpha, const real_t alphab, const real_t beta, const real_t sigma_n_c, const real_t nHSI, const real_t NSI, const real_t dt){

        real_t nh_square_dt = nHSI*nHSI*dt;
        real_t m = (alphab + beta)*nh_square_dt;
        real_t n = nHSI - (alpha + beta)*nHSI/sigma_n_c - alphab*nh_square_dt - 2.0*beta*nh_square_dt;
        real_t p = -nHSI*(1+x) - NSI - 1./(sigma_n_c*dt) + beta*nHSI/sigma_n_c + beta*nh_square_dt;
        real_t q = NSI + nHSI*x + x/(sigma_n_c*dt);

        return solve_3rd_order_polynomial(x, m, n, p, q);    
    }

    KOKKOS_INLINE_FUNCTION
    void spectrum_BBody(real_t* energy, real_t* spec, real_t temp, size_t size){
        real_t Estar = temp *  Units::constant_to_code_units(Units::KBOLTZ() / Units::eV());  // XXX vérifier si c'est bon comme ça
        real_t x = 0.0;
        for(size_t i=0; i<size; i++){
            x = energy[i] / Estar;
            spec[i] = x*x*x / (exp(x) - 1 + 1e-9); // adimensionalized spectrum
        }
    }

    KOKKOS_INLINE_FUNCTION
    void sigma_HI(real_t* egy, real_t* sig, size_t size){

        // Table E1 & E2 Rosdahl+
        real_t EION = 13.6; // eV
        real_t E0 = 0.4298; // eV
        real_t S0 = 5.475e-14; // cm2
        real_t P = 2.963;
        real_t ya = 32.88;

        real_t x = 0;
        real_t y = 0;

        // Formula E1 from Rosdahl +
        for(size_t i=0; i<size; i++){
            x = egy[i]/E0;
            y = sqrt(x*x);
            sig[i] = S0*((x-1.0)*(x-1.0))* pow(y,(0.5*P-5.5)) / pow((1.0 + sqrt(y/ya)),P);

            // Cross section is zero below ionisation energy
            if(x <= EION)
                sig[i] = 0;
       
            // Switch from cm2 to m2
            sig[i] = sig[i]*1e-4;
        } 
    }

    // Trapezoidal rule for integration
    real_t trapezoid(real_t* y, real_t* x, size_t size){
        real_t sum = 0.0;
        for(size_t i=0; i<size-1; i++)
            sum = sum + 0.5*(y[i]+y[i+1])*(x[i+1]-x[i]);
        return sum;
    }

    KOKKOS_INLINE_FUNCTION
    auto computeSigma(real_t temp){

        struct S {
            real_t sn;
            real_t se;
            real_t etyp;
        } s;

        // Max energy for computations (eV)
        real_t egymax = 500.0;

        // Sampling points number for energy
        const size_t negy = 163840;

        // An energy array in eV
        real_t egy[negy];
        real_t step = (egymax-13.6)/(negy-1.0);
        for(size_t i=0; i<negy; i++)
            egy[i] = 13.6 + i*step;

        // Ionization cross section as a function of energy
        real_t sig[negy];
        sigma_HI(egy, sig, negy); 

        real_t spec[negy];  
        spectrum_BBody(egy, spec, temp, negy);

        real_t sig_spec[negy];
        real_t spec_norm[negy];
        real_t sig_spec_norm[negy];

        for(size_t i=0; i<negy; i++){
            sig_spec[i] = sig[i]*spec[i];
            spec_norm[i] = spec[i]/(egy[i] + 1e-9);
            sig_spec_norm[i] = spec_norm[i]*sig[i];
        }

        // Number averaged cross section
        s.sn = trapezoid(sig_spec_norm, egy, negy) / trapezoid(spec_norm, egy, negy);

        // Energy averaged cross section
        s.se = trapezoid(sig_spec, egy, negy) / trapezoid(spec, egy, negy);

        // Typical energy
        s.etyp = trapezoid(spec, egy, negy) / trapezoid(spec_norm, egy, negy);

        printf("T=%f sigma_n=%e sigma_e=%e typical_energy=%f\n", temp, s.sn, s.se, s.etyp);

        return s;
    }
}
}