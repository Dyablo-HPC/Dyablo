#pragma once

#include "utils/units/Units.h"

namespace dyablo {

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
    real_t get_alpha_a(const real_t temp)
    {
        const real_t lambda = 2.0 * 157807.0 / temp;
        real_t alpha_ah = 1.269e-13;
        alpha_ah *= pow(lambda, 1.503);
        alpha_ah /= pow(1.0 + pow(lambda / 0.522, 0.47), 1.923);

        // Convert to m^{3}.s^{-1}
        alpha_ah *= 1e-6;

        return alpha_ah;
    }

    KOKKOS_INLINE_FUNCTION
    real_t get_alpha_b(const real_t temp)
    {
        const real_t lambda = 2.0 * 157807.0 / temp;

        real_t alpha_bh = 2.753e-14;
        alpha_bh *= pow(lambda, 1.5);
        alpha_bh /= pow(1.0 + pow(lambda / 2.74, 0.407), 2.242);

        // Convert to m^{3}.s^{-1}
        alpha_bh *= 1e-6;

        return alpha_bh;
    }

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

    // Case A - Recombination rate in cm^{3}.s^{-1} (Hui & Gnedin 1997)
    KOKKOS_INLINE_FUNCTION
    real_t alpha_ah(const real_t temp)
    {
        const real_t lambda = 2.0 * 157807.0 / temp;
        real_t res = 1.269e-13;
        res *= pow(lambda, 1.503);
        res /= pow(1.0 + pow(lambda / 0.522, 0.47), 1.923);

        // Convert to m^{3}.s^{-1}
        res *= 1e-6;
        return res;
    }

    // Case A - HII recombination cooling rate in erg.cm^{3}.s^{-1} (Hui & Gnedin
    // 1997)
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

    // Case B - Recombination rate from in cm^{3}.s^{-1} (Hui & Gnedin 1997)
    KOKKOS_INLINE_FUNCTION
    real_t alpha_bh(const real_t temp)
    {
        const real_t lambda = 2.0 * 157807.0 / temp;
        real_t res = 2.753e-14;

        res *= lambda * lambda / sqrt(lambda);

        res /= pow(1.0 + pow(lambda / 2.74, 0.407), 2.242);

        // Convert to m^{3}.s^{-1}
        res *= 1e-6;
        return res;
    }

    // HI collisional ionisation coefficient in cm^{3}.s^{-1}.K^{3/2} (Hui & Gnedin
    // 1997)
    KOKKOS_INLINE_FUNCTION
    real_t beta_h(const real_t temp)
    {
        const real_t lambda = 2.0 * 157807.0 / temp;
        real_t res = 21.11 * sqrt(temp) / (temp * temp) * exp(-0.5 * lambda) * pow(lambda, -1.089);

        res /= pow(1.0 + pow(lambda / 0.354, 0.874), 1.01);

        // Convert to m^{3}.s^{-1}
        res *= 1e-6;
        return res;
    }

    // Collisional ionisation cooling in erg.cm^{3}.s^{-1} (Maselli et al. 2003)
    KOKKOS_INLINE_FUNCTION
    real_t ksi_h0(const real_t temp)
    {
        const real_t t0 = sqrt(temp);
        const real_t t1 = 0.0031622776601683;
        real_t res = 1.27e-21 * t0 / (1.0 + t0 * t1);

        res *= exp(-157809.1 / temp);

        // Convert to J.m^{3}.s^{-1}
        res *= 1e-13;
        return res;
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

    // Collisional exciation cooling for H0 in erg.cm^{3}.s^{-1} (Maselli et al.
    // 2003)
    KOKKOS_INLINE_FUNCTION
    real_t psi_h0(const real_t temp)
    {
        const real_t t0 = 0.0031622776601683;
        real_t res = 7.5e-19 / (1.0 + t0 * sqrt(temp));

        res *= exp(-118348.0 / temp);

        // Convert to J.m^{3}.s^{-1}
        res *= 1e-13;
        return res;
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

    // Total cooling rate (sum of terms below) in erg.cm^{3}.s^{-1}
    KOKKOS_INLINE_FUNCTION
    real_t cooling_rate(const real_t temp, const real_t x)
    {
        const real_t t0 = x * x;
        const real_t t1 = 1.0 - x;
        const real_t t2 = t1 * t1;
        return (beta_bremsstrahlung(temp) + eta_h0(temp)) * t0 +
            (psi_h0(temp) + ksi_h0(temp)) * t2;
    }

    KOKKOS_INLINE_FUNCTION
    real_t cooling_rate_density(const real_t temp, const real_t nH, const real_t x_n)
    {
        const real_t t0 = nH * x_n;
        const real_t t1 = t0 * t0;
        const real_t t2 = t0 * nH - t1;

        return (beta_bremsstrahlung(temp) + eta_h0(temp)) * t1 + (psi_h0(temp) + ksi_h0(temp)) * t2;
    }

    KOKKOS_INLINE_FUNCTION
    real_t heating_rate(const real_t nH, const real_t x, const real_t x_n, const real_t N)
    {
        const real_t e = (20.28 - 13.6) * 1.60218e-19;
        // Short time step
        return nH * (1. - x_n) * N * Units::SIGMAC * e;
    }

    // TODO: FUNCTION IS NOT SAFE !!!!!!!!!
    KOKKOS_INLINE_FUNCTION
    real_t get_root_newton_raphson(const real_t a, const real_t b, const real_t c,
                                const real_t d, const real_t guess)
    {
        real_t x = guess;
        real_t f = HUGE_VAL;
        real_t df, t2, t3;

        while (fabs(f) >= Units::NEWTON_EPS) {
            // Intermediate variables
            t2 = x * x;
            t3 = x * t2;

            // Polynomial and derivative evaluation
            f = a * t3 + b * t2 + c * x + d;
            df = 3. * a * t2 + 2. * b * x + c;

            x -= f / df;
        }
        return x;
    }

    KOKKOS_INLINE_FUNCTION
    real_t solve_raphson_newton(const real_t x, const real_t m, const real_t n, const real_t q, const real_t p){

        real_t xnew = 0.0;
        int nmax = 500;
        real_t error = 1e3;

        real_t xold = x;
        int i = 0;
        while((error>1e-6) && (i<nmax)){
            real_t a = m*xold*xold*xold + n*xold*xold + p*xold + q;
            real_t b = 3*m*xold*xold + 2*n*xold + p;
            xnew = xold - a/b;
            if(isnan(xnew)){
                xnew = xold;
                printf("nan\n");
            }
            error = abs((xnew-xold)/xold);
            xold =  xnew;
            i = i+1;
        }

        xnew = FMIN(1.0-1e-6,xnew);
        xnew = FMAX(1e-6,xnew);

        return xnew;
    }

}