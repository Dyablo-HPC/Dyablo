#include "SourceUpdate_base.h"
#include "ionization/Ionization_utils.h"

namespace dyablo{

namespace{
  enum VarIndex_Chem{ Irho, Ie_tot, Irho_vx, Irho_vy, Irho_vz, Ie_rad, Ifx_rad, Ify_rad, Ifz_rad, Irho_HII, Izreion,Isrc };
}


/**
 * @brief Ionization 'Chem' source term
 */
class SourceUpdate_Ionization_Chem : public SourceUpdate
{
private:
  ForeachCell& foreach_cell;
  Timers& timers;

  real_t gamma0;
  real_t subcycling_frac_change;
  real_t subcycling_nitmax;
  real_t spawn_rate_physical;
  real_t sigma_n_c;
  real_t sigma_e_c;
  real_t typical_energy;
  real_t small_erad;
  real_t c_rad;
  real_t temperature_bb;

  using Volume_over_time = decltype( Units::code_units().getUnit<Units::Volume>()/Units::code_units().getUnit<Units::Time>() );
  using Length_over_time = decltype( Units::code_units().getUnit<Units::Length>()/Units::code_units().getUnit<Units::Time>() );
  using Joule_over_time = decltype( Units::code_units().getUnit<Units::Energy>()/Units::code_units().getUnit<Units::Time>() );
  using Joule_over_time_Temperature = decltype( Units::code_units().getUnit<Units::Energy>()/Units::code_units().getUnit<Units::Time>()/Units::code_units().getUnit<Units::Temperature>() );
  using Joule_Volume_over_time = decltype( Units::code_units().getUnit<Units::Energy>() * Units::code_units().getUnit<Units::Volume>()/Units::code_units().getUnit<Units::Time>() );
  using Joule_Volume_over_time_Temperature = decltype( Units::code_units().getUnit<Units::Energy>() * Units::code_units().getUnit<Units::Volume>()/Units::code_units().getUnit<Units::Time>()/Units::code_units().getUnit<Units::Temperature>() );
  using PhotonRate = decltype( Units::mol()/Units::s()/Units::kg());
  using PhotonDensity = decltype(Units::mol()/Units::m3());
  using PhotonFlux = decltype(Units::mol()/Units::m2()/Units::s());
  using AtomDensity = PhotonDensity;
  using EnergyUnit = Units::Energy;
  using MassDensity = decltype(Units::kg()/Units::m3());

  using Joule_over_Temperature = decltype( Units::code_units().getUnit<Units::Energy>() /Units::code_units().getUnit<Units::Temperature>() );
  real_t xmin,xmax,ymin,ymax,zmin,zmax;

public:
  SourceUpdate_Ionization_Chem(
        ConfigMap& configMap,
        ForeachCell& foreach_cell,
        Timers& timers )
  : foreach_cell(foreach_cell),
    timers(timers),

    gamma0(configMap.getValue<real_t>("hydro", "gamma0", 1.666)),
    subcycling_frac_change(configMap.getValue<real_t>("rad", "subcycling_frac_change", 0.1)),
    subcycling_nitmax(configMap.getValue<real_t>("rad", "subcycling_nitmax", 1000)),
    spawn_rate_physical(configMap.getValue_in_code_unit<PhotonRate>("rad", "spawn_rate", 1e10)),  // photons/s/kg
    small_erad(configMap.getValue<real_t>( "rad", "small_erad", 1e30 )),
    c_rad(configMap.getValue_in_code_unit<Units::Velocity>("rad", "c_rad", "speedoflight")),
    temperature_bb(configMap.getValue_in_code_unit<Units::Temperature>("rad", "temp_black_body", 1e5)),
    xmin( configMap.getValue<real_t>("mesh", "xmin", 0.0) ),
    xmax( configMap.getValue<real_t>("mesh", "xmax", 0.0) ),
    ymin( configMap.getValue<real_t>("mesh", "ymin", 0.0) ),
    ymax( configMap.getValue<real_t>("mesh", "ymax", 0.0) ),
    zmin( configMap.getValue<real_t>("mesh", "zmin", 0.0) ),
    zmax( configMap.getValue<real_t>("mesh", "zmax", 0.0) )
  {
    // Compute sigma_n, sigma_e and typical energy in code units
    auto s = computeSigma(this->temperature_bb);
    this->sigma_n_c = (s.sn * Units::m2()).convert_to(Units::code_units().getUnit<Units::Area>()) * this->c_rad;
    this->sigma_e_c = (s.se * Units::m2()).convert_to(Units::code_units().getUnit<Units::Area>()) * this->c_rad;
    this->typical_energy = (s.etyp * Units::eV()).convert_to(Units::code_units().getUnit<Units::Energy>());
  }

  void update( UserData &U, ScalarSimulationData& scalar_data)
  {
    ForeachCell& foreach_cell = this->foreach_cell;

    timers.get("SourceUpdate_Ionization_Chem").start();

    UserData::FieldAccessor Uout = U.getAccessor( 
      {
        {"rho_next",    Irho    }, 
        {"e_tot_next",  Ie_tot  }, 
        {"rho_vx_next", Irho_vx },
        {"rho_vy_next", Irho_vy },
        {"rho_vz_next", Irho_vz }, 
        {"e_rad_next",  Ie_rad  }, 
        {"fx_rad_next", Ifx_rad },
        {"fy_rad_next", Ify_rad },
        {"fz_rad_next", Ifz_rad }, 
        {"rho_HII",     Irho_HII},
        {"zreion",      Izreion },
        {"src", Isrc},
      });

    // This entire function is in physical units now
    // We convert to comoving variables at the very end

    // There is an ambiguity in code units and Kelvins
    // We might want to write everything in code units, and then punctually convert the temperatures in K when used as ther argument of the reionization functions

    // New function (ongoing)

    // Define variables
    real_t dt, aexp, spawn_rate;
    real_t gamma0, kB, ctilde, mH;
    real_t subcycling_nitmax;

    // Units
    auto code_time = Units::code_units().getUnit(Units::s());
    auto code_atom_density = Units::code_units().getUnit<AtomDensity>();
    auto code_length = Units::code_units().getUnit<Units::Length>();
    auto code_volume_over_time = Units::code_units().getUnit<Volume_over_time>();
    auto code_length_over_time = Units::code_units().getUnit<Length_over_time>();
    auto code_mass_density = Units::code_units().getUnit<MassDensity>();
    auto code_energy = Units::code_units().getUnit<Units::Energy>();
    audo code_joule_over_time = Units::code_units().getUnit<Joule_over_time>();
    audo code_joule_over_time_temperature = Units::code_units().getUnit<Joule_over_time_Temperature>();
    audo code_joule_volume_over_time = Units::code_units().getUnit<Joule_Volume_over_time>();
    audo code_joule_volume_over_time_temperature = Units::code_units().getUnit<Joule_Volume_over_time_Temperature>();

    auto N_unit = Units::atom() / (code_length*code_length*code_length);
    auto F_unit = Units::atom() / (code_length*code_length*code_time);


    // Real global variables
    aexp = scalar_data.get<real_t>("aexp");

    dt = scalar_data.get<real_t>("dt"); // Already in code units (?), but comoving
    dt = Units::supercomoving_to_physical<Units::Time>(dt, aexp); // Convert to physical units (non-comoving)

    spawn_rate = this->spawn_rate_physical; // Already in code units (?)

    subcycling_nitmax = this->subcycling_nitmax;
    gamma0 = this->gamma0;
    ctilde = this->c_rad // Already in code units (SI)

    // code units = SI ?
    kB = Units::constant_to_code_units(Units::KBOLTZ()); // Convert to code units
    mH = Units::constant_to_code_units(Units::PROTON_MASS()); // Convert to code units


    // Temporary parameters (to be relocated elsewhere)
    // For now, these values are in CGS

    real_t x_MIN = 1e-20; // Minimum ionization fraction
    real_t x_FM = 1e-6; // Minimum ionization fraction at which to consider fraction
    real_t x_FRAC = 0.1;
    real_t one_over_x_FRAC = 1.0/x_FRAC;

    real_t smallNp = 1e-30; // Minimum photon density (rt_parameters.f90)
    real_t Np_MIN = 1e-13; // Minimum photon density at which to consider fraction
    real_t Np_FRAC = 0.2; 
    real_t one_over_Np_FRAC = 1.0/Np_FRAC;

    real_t Fp_MIN = 1e-13 * ctilde; // Minimum photon flux at which to consider fraction
    real_t Fp_FRAC = 0.5; 
    real_t one_over_Fp_FRAC = 1.0/Fp_FRAC;

    real_t Tmu_min_fix = 1.0e-2; // Minimum temperature Tmu (in K)
    real_t Tmu_MIN = 0.1; // Minimum temperature at which to consider fraction
    real_t Tmu_FRAC = 0.1;
    real_t one_over_Tmu_FRAC = 1.0/Tmu_FRAC;


    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

    foreach_cell.foreach_cell( "SourceUpdate_Ionization_Chem", Uout.getShape(), 
      KOKKOS_LAMBDA(const ForeachCell::CellIndex& iCell_Uout) 
    {
      [[maybe_unused]] auto size = cells.getCellSize(iCell_Uout);
      DYABLO_ASSERT_KOKKOS_DEBUG( size[IX] == size[IY] && size[IX] == size[IZ], "Only square cells supported" );
      real_t V = size[IX]*size[IY]*size[IZ];

      // current zreion value
      real_t zreion = Uout.at(iCell_Uout, VarIndex_Chem::Izreion);

      // local source (mass density of stars already in code units)
      real_t src_contrib, stell_mass; 

      src_contrib = Uout.at(iCell_Uout, VarIndex_Chem::Isrc); // Already in code mass / volume, but comoving (?)
      src_contrib = Units::supercomoving_to_physical<MassDensity>(src_contrib, aexp); // Convert to physical units (non-comoving)
      stell_mass = src_contrib; // in code_units

      
      // Start thermochemistry loop (in full code units, i.e. in SI units)
      real_t tleft, ddt;
      real_t rho, rho_u, rho_v, rho_w;
      real_t e_cin, e_tot, pressure;

      real_t mu, TK, fred;
      real_t xHI, xHII, Tmu, Np, FpX, FpY, FpZ;

      int nb_iter;
      bool continue_loop;
      

      // Read local variables
      // For now, they are in comoving code units
      rho = Uout.at(iCell_Uout, VarIndex_Chem::Irho); 
      rho_u = Uout.at(iCell_Uout, VarIndex_Chem::Irho_vx);
      rho_v = Uout.at(iCell_Uout, VarIndex_Chem::Irho_vy);
      rho_w = Uout.at(iCell_Uout, VarIndex_Chem::Irho_vz);


      // Compute hydrogen ionisation fraction
      xHII = Uout.at(iCell_Uout, VarIndex_Chem::Irho_HII) / Uout.at(iCell_Uout, VarIndex_Chem::Irho); // Dimensionless and non-comoving due to the fraction
      mu = 1.0 / (1.0 + xHII);


      // Compute temperatures
      e_cin = 0.5 * (rho_u*rho_u + rho_v*rho_v + rho_w*rho_w)/rho;
      e_tot = Uout.at(iCell_Uout, VarIndex_Chem::Ie_tot;
      e_cin = Units::supercomoving_to_physical<Units::Energy>(e_cin, aexp); // Convert to physical units
      e_tot = Units::supercomoving_to_physical<Units::Energy>(e_tot, aexp); // Convert to physical units
      rho = Units::supercomoving_to_physical<MassDensity>(rho, aexp); // Convert to physical units

      pressure = (e_tot - e_cin)*(gamma0-1.0);
      // TK = pressure /( (gamma0 - 1.0) * 1.5 * nH * kB) * mu; // In code units
      // Tmu = TK / mu; // In code units
      Tmu = pressure /( (gamma0 - 1.0) * 1.5 * nH * kB); // In code units
      
      TK = (Tmu * mu * code_temperature).convert_to(Units::K()); // Real temperature, converted to K (used as an argument of ionization rate functions)

      // TK = (TK * code_temperature).convert_to(Units::K()); // Convert to K
      // Tmu = (Tmu * code_temperature).convert_to(Units::K()); // Convert to K
      // rho = (rho * code_mass_density).convert_to(code_mass_density); // Convert to code units


      // Compute photon density
      Np = (Uout.at(iCell_Uout, VarIndex_Chem::Ie_rad) * code_atom_density).convert_to(N_unit); // Convert to code units
      Np = Units::supercomoving_to_physical<PhotonDensity>(Np, aexp); // Convert to physical units (non-comoving)


      // Local Flux
      FpX = (Uout.at(iCell_Uout, VarIndex_Chem::Ifx_rad) * code_photon_flux).convert_to(F_unit); // Convert to code units;
      FpY = (Uout.at(iCell_Uout, VarIndex_Chem::Ify_rad) * code_photon_flux).convert_to(F_unit); // Convert to code units;
      FpZ = (Uout.at(iCell_Uout, VarIndex_Chem::Ifz_rad) * code_photon_flux).convert_to(F_unit); // Convert to code units;
      FpX = Units::supercomoving_to_physical<PhotonFlux>(FpX, aexp); // Convert to physical units (non-comoving)
      FpY = Units::supercomoving_to_physical<PhotonFlux>(FpY, aexp); // Convert to physical units (non-comoving)
      FpZ = Units::supercomoving_to_physical<PhotonFlux>(FpZ, aexp); // Convert to physical units (non-comoving)


      // Ensure variables are within bounds
      Tmu = std::max(Tmu, Tmu_min_fix);
      xHII = std::min(std::max(xHII, x_MIN));
      Np = std::max(Np_MIN, Np);

      fred = std::sqrt(FpX*FpX + FpY*FpY + FpZ*FpZ)/(ctilde * Np);
      if (fred > 1.0)
      {
        FpX = FpX/fred;
        FpY = FpY/fred;
        FpZ = FpZ/fred;
      }
      

      // Initialize time budget in that cell
      tleft = dt // Time left in dt
      ddt = dt // First guess at sub-timestep lengths

      continue_loop = true;
      nb_iter = 0;

      real_t dt_rec;
      real_t x_tot;
      real_t dxHI; dxHII, dTmu, dNp, dFpX, dFpY, dFpZ;
      real_t nH, nHI, nHII;
      real_t ne, neInit;
      real_t fracMax, dUU;

      real_t recRad, phAbs;
      real_t alpha, beta;
      real_t sigma_n_c, sigma_e_c;
      real_t dNpdt_time_ddt;
      real_t PHrate, Hrate, CoolRate, dCooldT, dCdTmu;
      real_t ebar_HI, eion_HI;
      real_t ci_HI, ce_HI, r_HII, bre, com;
      real_t ci_HI_prime, ce_HI_prime, r_HII_prime, bre_prime, com_prime;
      real_t X_nHkb, rate, dRate;
      real_t photoRate, cr, de;

      while (continue_loop && (nb_iter < subcycling_nitmax))
      {

        // ------------------------------- cool_step() function from Ramses -------------------------------
        
        dt_rec = ddt;

        // Define variables for update values (we use the notation from RAMSES)
        // We use these variables during the update, which allows us to systematically use the updated values, whevener available
        dTmu = Tmu;
        dxHII = xHII;
        dNp = Np;
        dFpX = FpX;
        dFpY = FpY;
        dFpZ = FpZ;

        // Local abundances
        nH = rho/mH;
        xHI = std::max(1.0 - dxHII, x_MIN);
        nHI = nH * xHI;
        nHII = nH * dxHII;
        ne = nH * dxHII;
        neInit = ne;

        // Temperature
        mu = 1.0 / (1.0 + dxHII); // Assume there is only hydrogen HI and HII
        // TK = dTmu * mu;
        TK = (dTmu * mu * code_temperature).convert_to(Units::K()); // In K

        // Criterion used to compute the timestep of the next TC subcycle
        fracMax = 0.0;


        // ------------ Update photon density and flux ------------

        recRad = 0.0;
        phAbs = 0.0;

        // Emision from gas
        alpha = get_alpha_a(TK) - get_alpha_b(TK); // In m^{3}.s^{-1}
        alpha = (alpha * Units::m3() / Units::s()).convert_to( code_volume_over_time ); // Convert to code units
        recRad = recRad + alpha * nHII * ne

        // Absorption/Scattering of photons by gas
        sigma_n_c = this->sigma_n_c; // Already in code units
        phAbs = nHI * sigma_n_c;
       
        // Update N
        dNpdt_time_ddt = (spawn_rate * ddt * stell_mass * code_atom_density).convert_to(N_unit); // Increase the photons number density due to sources. In code units.
        dNp = std::max(smallNp, (ddt * recRad + dNpdt_time_dt + dNp) / (1.0 + ddt * phAbs));

        // Check ddt size
        dUU = std::abs(dNp - Np) / (Np + Np_MIN) * one_over_Np_FRAC;
        if (dUU > 1.0) // ddt is too big
        {
          ddt = ddt / 2.0;
          continue; // restart the loop with a small ddt
        }
        fracMax = std::max(fracMax, dUU);

        // Update F
        // dFp/dt = 0
        dFpX = dFpX / (1.0 + ddt * phAbs);
        dFpY = dFpY / (1.0 + ddt * phAbs);
        dFpZ = dFpZ / (1.0 + ddt * phAbs);

        fred = std::sqrt(dFpX*dFpX + dFpY*dFpY + dFpZ*dFpZ)/(ctilde * dNp);
        if (fred > 1.0)
        {
          dFpX = dFpX/fred;
          dFpY = dFpY/fred;
          dFpZ = dFpZ/fred;
        }

        // Check ddt size
        dUU = std::abs(dFpX - FpX) / abs(FpX + Fp_MIN) * one_over_Fp_FRAC;
        dUU = std::max(dUU, abs(dFpY - FpY) / abs(FpY + Fp_MIN) * one_over_Fp_FRAC);
        dUU = std::max(dUU, abs(dFpZ - FpZ) / abs(FpY + Fp_MIN) * one_over_Fp_FRAC);
        if (dUU > 1.0) // ddt is too big
        {
          ddt = ddt / 2.0;
          continue; // restart the loop with a small ddt
        }
        fracMax = std::max(fracMax, dUU);


        // ------------ Momentum transfer from photons to gas ?  ------------

        // This is where it is done in RAMSES


        // ------------ Update temperature ------------

        // Heating rate
        Hrate = 0.0;
        sigma_e_c = this->sigma_e_c; // Already in code units
        ebar_HI = this->typical_energy; // Already in code units
        eion_HI = 13.6 * Units::eV().convert_to(code_energy); // Convert 13.6 eV to code units
        PHrate = sigma_e_c * ebar_HI - sigma_n_c * eion_HI;
        PHrate = std::max(PHrate, 0.0);
        Hrate = Hrate + dNp * nHI * PHrate;


        // Cooling rate
        // These should be in code units
        // J = kg.m^{2}.s^{-2}

        // Coll. Ionization Cooling
        ci_HI = ksi_h0(TK); // In J.m^{3}.s^{-1}
        ci_HI = (ci_HI * Units::J() * Units::m3() / Units::s()).convert_to( code_joule_volume_over_time ); // Convert to code units
        ci_HI *= ne * nHI;

        ci_HI_prime = dksidT_h0(TK); // In J.m^{3}.s^{-1}.K^{-1}
        ci_HI_prime = (ci_HI_prime * Units::J() * Units::m3() / Units::s() / Units::K()).convert_to( code_joule_volume_over_time_temperature ); // Convert to code units
        ci_HI_prime *= ne * nHI;

        // Collisional excitation cooling
        ce_HI = psi_h0(TK); // In J.m^{3}.s^{-1}
        ce_HI = (ce_HI * Units::J() * Units::m3() / Units::s()).convert_to( code_joule_volume_over_time ); // Convert to code units
        ce_HI *= ne * nHI;

        ce_HI_prime = dpsidT_h0(TK); // In J.m^{3}.s^{-1}.K^{-1}
        ce_HI_prime = (ce_HI_prime * Units::J() * Units::m3() / Units::s() / Units::K()).convert_to( code_joule_volume_over_time_temperature ); // Convert to code units
        ce_HI_prime *= ne * nHI;

        // Recombination Cooling
        r_HII = eta_HII_A(TK); // In J.m^{3}.s^{-1}. TODO function : difference between Ramses (Hui & Gnedin 1997) and Dyablo (Maselli et al. 2003)
        r_HII = (r_HII * Units::J() * Units::m3() / Units::s()).convert_to( code_joule_volume_over_time ); // Convert to code units
        r_HII *= ne * nHII;

        r_HII_prime = deta_HII_A_dT(TK); // In J.m^{3}.s^{-1}.K^{-1}. TODO function
        r_HII_prime = (r_HII_prime * Units::J() * Units::m3() / Units::s() / Units::K()).convert_to( code_joule_volume_over_time_temperature ); // Convert to code units
        r_HII_prime *= ne * nHII;

        // Bremsstrahlung
        bre = beta_bremsstrahlung(TK); // In J.m^{3}.s^{-1} 
        bre = (bre * Units::J() * Units::m3() / Units::s()).convert_to( code_joule_volume_over_time ); // Convert to code units
        bre *= bre * nHII;

        bre_prime = dbetadT_bremsstrahlung(TK); // In J.m^{3}.s^{-1}.K^{-1}
        bre_prime = (bre_prime * Units::J() * Units::m3() / Units::s() / Units::K()).convert_to( code_joule_volume_over_time_temperature ); // Convert to code units
        bre_prime *= ne * nHII;

        // Compton Cooling
        com = omega_compton(TK, a_exp); // In J.s^{-1}
        com = (r_HII * Units::J() / Units::s()).convert_to( code_joule_over_time ); // Convert to code units
        com *= ne;

        com_prime = domegadT_compton(TK, a_exp); // J.s^{-1}.K^{-1}
        com_prime = (r_HII * Units::J() / Units::s() / Units::K()).convert_to( code_joule_over_time_temperature ); // Convert to code units
        com_prime *= ne;

        // Overall Cooling
        CoolRate = ci_HI + r_HII + ce_HI + com + bre;
        dCooldT = ci_HI_prime + r_HII_prime + ce_HI_prime + com_prime + bre_prime;
        dCdTmu = dCdT * mu;


        // Total rate
        // X_nHkb = 1.0 / (1.5 * nH * kB); // gamma=5/3 hardcoded here. should we change?
        X_nHkb = (gamma0 - 1.0) / (nH * kB);
        rate = X_nHkb * (Hrate - Crate);
        dRate = -X_nHkb * (dCdTmu);

        // First order dt constrain
        dUU = std::abs(std::max(Tmu_min_fix, Tmu + rate * ddt) - Tmu);

        // New Tmu value
        dTmu = std::max(Tmu_min_fix, Tmu + rate*ddt/(1.0 - dRate*ddt));
        dUU = std::max(dUU, std::abs(dTmu - Tmu)) / (Tmu + Tmu_MIN) * one_over_Tmu_FRAC;
        if (dUU > 1.0) // ddt is too big
        {
          ddt = ddt / 2.0;
          continue; // restart the loop with a small ddt
        }
        fracMax = std::max(fracMax, dUU);

        // Update temperature
        // TK = dTmu * mu;
        TK = (dTmu * mu * code_temperature).convert_to(Units::K()); // In K


        // ------------ Update hydrogen ------------

        // Update xHI (even if there is no H2, for stability)
        alpha = get_alpha_a(TK); // In m^{3}.s^{-1}
        beta = beta_HI(TK); // TODO function : in m^{3}.s^{-1}
        alpha = (alpha * Units::m3() / Units::s()).convert_to( code_volume_over_time ); // Convert to code units
        beta = (beta * Units::m3() / Units::s()).convert_to( code_volume_over_time ); // Convert to code units

        cr = alpha * ne * dxHII // HI creation
        photoRate = 0.0;
        photoRate = sigma_n_c  * dNp;
        de = beta * ne + photoRate;
        dxHI = (cr * ddt + xHI) / (1.0 + de * ddt);
        dxHI = std::min(std::max(dxHI, x_MIN), 1.0);

        // Update xHII
        cr = (beta * ne + photoRate) * dxHI;
        de = alpha * ne;
        dxHII = (cr * ddt + dxHII) / (1.0 + de * ddt);
        dxHII = std::min(std::max(dxHII, x_MIN), 1.0);

        // Atomic conservation of H
        x_tot = dxHI + dxHII;
        dxHI = dxHI / x_tot;
        dxHII = dxHII / x_tot;

        // Check timestep for hydrogen update
        dUU = 0.0
        dUU = std::max(dUU, std::abs((dxHI - xHI) / (xHI + x_FM)));
        dUU = std::max(dUU, std::abs(dxHII - xHII) / (xHII + x_FM)) * one_over_x_FRAC;
        if (dUU > 1.0) // ddt is too big
        {
          ddt = ddt / 2.0;
          continue; // restart the loop with a small ddt
        }
        fracMax = std::max(fracMax, dUU);


        // Check fractional change in election abundance
        ne = nH * dxHII;
        dUU = std::abs((ne - neInit)) / (neInit + x_FM) * one_over_x_FRAC;
        if (dUU > 1.0) // ddt is too big
        {
          ddt = ddt / 2.0;
          continue; // restart the loop with a small ddt
        }
        fracMax = std::max(fracMax, dUU);

        // Determine the timestep for the next TC subcycle
        if (fracMax < 0.5)
        {
          dt_rec = ddt * 2.0;
        }
        else
        {
          dt_rec = ddt;
        }


        // ------------------------------- Update TC variables -------------------------------

        Tmu = dTmu;
        xHII = dxHII;
        Np = dNp;
        FpX = dFpX;
        FpY = dFpY;
        FpZ = dFpZ;

        nb_iter += 1;
        tleft = tleft - ddt;
        if (tleft <= 0.0) // Stop at the end of the TC cycle, when a time dt (local dyablo timestep) has passed
        {
          continue_loop = false;
        }

        ddt = std::min(dt_rec, tleft);

      }


      // ------------------------------- Save final variables at the end of the TC cycle -------------------------------

      real_t pressure_new;
      real_t e_tot_new;

      mu = 1.0 / (1.0 + xHII);
      // TK = Tmu * mu;
      // pressure_new = (gamma0 - 1.0) * 1.5 * nH*(1.0+xHII) * kB * TK
      pressure_new = (gamma0 - 1.0) * 1.5 * nH * kB * Tmu
      e_tot_new = e_cin + pressure_new/(gamma0-1.0);

      // Store results
      // Convert to comoving variables
      // Stay in code units ?
      Uout.at(iCell_Uout, VarIndex_Chem::Ie_rad) = Units::physical_to_supercomoving<PhotonDensity>((Np * N_unit).convert_to(code_atom_density), aexp); 
      Uout.at(iCell_Uout, VarIndex_Chem::Ifx_rad) = Units::physical_to_supercomoving<PhotonFlux>(FpX, aexp);
      Uout.at(iCell_Uout, VarIndex_Chem::Ify_rad) = Units::physical_to_supercomoving<PhotonFlux>(FpY, aexp);
      Uout.at(iCell_Uout, VarIndex_Chem::Ifz_rad) = Units::physical_to_supercomoving<PhotonFlux>(FpZ, aexp);
      Uout.at(iCell_Uout, VarIndex_Chem::Irho_HII) = Units::physical_to_supercomoving<MassDensity>(xHII * rho, aexp);
      Uout.at(iCell_Uout, VarIndex_Chem::Ie_tot) = Units::physical_to_supercomoving<Units::Energy>(e_tot_new, aexp);

      if((zreion>0)&&(xnew>0.5)){
        //record the reionization redshift
        real_t local_zreion = 1.0/aexp -1.0;
        Uout.at(iCell_Uout, VarIndex_Chem::Izreion) = local_zreion;
      }

    }
    );


    

    


    // // --------------------- Old function (to be removed) ---------------------

    // real_t dt = scalar_data.get<real_t>("dt");
    // real_t aexp = scalar_data.get<real_t>("aexp");

    // real_t sigma_n_c = Units::physical_to_supercomoving<Volume_over_time>(this->sigma_n_c, aexp);  // Area * velocity = volume/time
    // real_t sigma_e_c = Units::physical_to_supercomoving<Volume_over_time>(this->sigma_e_c, aexp);  // Area * velocity = volume/time
    // real_t typical_energy = Units::physical_to_supercomoving<Units::Energy>(this->typical_energy, aexp);
    // real_t spawn_rate = Units::physical_to_supercomoving<PhotonRate>(this->spawn_rate_physical, aexp);

    // real_t ctilde = Units::physical_to_supercomoving<Units::Velocity>(this->c_rad, aexp);
    // real_t small_erad = this->small_erad;

    // real_t gamma0 = this->gamma0;
    // real_t subcycling_frac_change = this->subcycling_frac_change;
    // real_t subcycling_nitmax = this->subcycling_nitmax;

    // real_t kboltz_cu_phys = Units::constant_to_code_units(Units::KBOLTZ());
    // // real_t kboltz_cu = Units::constant_to_code_units(Units::KBOLTZ());

    // real_t kboltz_cu = Units::physical_to_supercomoving<Joule_over_Temperature>(kboltz_cu_phys, aexp); // covert to comobile


    // real_t proton_mass_cu = Units::constant_to_code_units(Units::PROTON_MASS());

    // auto code_length = Units::code_units().getUnit<Units::Length>();
    // auto N_unit = Units::atom() / (code_length*code_length*code_length); 
    // auto code_density = Units::code_units().getUnit<Units::Density>();
    // auto code_atom_density = Units::code_units().getUnit<AtomDensity>();
    // auto code_temperature = Units::code_units().getUnit<Units::Temperature>();
    // Volume_over_time code_volume_over_time = Units::code_units().getUnit<Volume_over_time>();
    // Joule_Volume_over_time code_joule_volume_over_time = Units::code_units().getUnit<Joule_Volume_over_time>();
    // EnergyUnit code_energy = Units::code_units().getUnit<Units::Energy>();

    // ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

  //   foreach_cell.foreach_cell( "SourceUpdate_Ionization_Chem", Uout.getShape(), 
  //     KOKKOS_LAMBDA(const ForeachCell::CellIndex& iCell_Uout) 
  //   {
  //     [[maybe_unused]] auto size = cells.getCellSize(iCell_Uout);
  //     DYABLO_ASSERT_KOKKOS_DEBUG( size[IX] == size[IY] && size[IX] == size[IZ], "Only square cells supported" );
  //     real_t V = size[IX]*size[IY]*size[IZ];

  //     // Local Gaz density
  //     real_t rho = Uout.at(iCell_Uout, VarIndex_Chem::Irho);

  //     // Local atom number density
  //     auto nH_u = rho*code_density / Units::PROTON_MASS() * Units::atom();
  //     real_t nH = nH_u.convert_to( N_unit );  // atom / length^3

  //     // Local photon number density
  //     real_t N = (Uout.at(iCell_Uout, VarIndex_Chem::Ie_rad) * code_atom_density).convert_to(N_unit);
  //     real_t N_new = N;

  //     // Local Flux
  //     real_t FX_old = Uout.at(iCell_Uout, VarIndex_Chem::Ifx_rad);
  //     real_t FY_old = Uout.at(iCell_Uout, VarIndex_Chem::Ify_rad);
  //     real_t FZ_old = Uout.at(iCell_Uout, VarIndex_Chem::Ifz_rad);
  //     real_t FX_new = FX_old;
  //     real_t FY_new = FY_old;
  //     real_t FZ_new = FZ_old;

  //     // Local ionisation fraction
  //     real_t x_old = Uout.at(iCell_Uout, VarIndex_Chem::Irho_HII)/Uout.at(iCell_Uout, VarIndex_Chem::Irho);
  //     real_t xnew = x_old;

  //     // Derive pressure
  //     real_t e_tot = Uout.at(iCell_Uout, VarIndex_Chem::Ie_tot);
  //     real_t rho_u = Uout.at(iCell_Uout, VarIndex_Chem::Irho_vx);
  //     real_t rho_v = Uout.at(iCell_Uout, VarIndex_Chem::Irho_vy);
  //     real_t rho_w = Uout.at(iCell_Uout, VarIndex_Chem::Irho_vz);
  //     real_t e_cin = 0.5 * (rho_u*rho_u + rho_v*rho_v + rho_w*rho_w)/rho;
  //     real_t pressure = (e_tot - e_cin)*(gamma0-1.0);

  //     real_t e_tot_new = e_tot;

  //     // Derive temperature (comobile)
  //     real_t temp_old = pressure /( (gamma0 - 1.0) * 1.5 * nH*(1+x_old) * kboltz_cu);
  //     real_t temp_new = temp_old;

  //     // Local timeStep
  //     real_t dt_local = dt;
  //     real_t time_sum = 0;
  //     int nb_iter = 0;

  //     // local source (mass density of stars already in code units)
  //     real_t src_contrib = Uout.at(iCell_Uout, VarIndex_Chem::Isrc); // in code mass / volume
  //     real_t stell_mass = src_contrib; // in code_units

  //     //current zreion value
  //     real_t zreion = Uout.at(iCell_Uout, VarIndex_Chem::Izreion);

  //     // Sub-cycling. We stop when we reach the expected time step
  //     while( time_sum<dt && nb_iter <subcycling_nitmax){
  //       // Increase the photons number density due to sources
  //       real_t deltaN = (spawn_rate * dt_local * stell_mass * code_atom_density).convert_to(N_unit);
  //       N_new = N + deltaN;   // mol/s/kg * s * kg/V => mol/V 
  //    // N = N + (dt_local*spawn_rate/V * code_atom_density).convert_to(N_unit);  // stromgren

  //       real_t temp_old_phy = Units::supercomoving_to_physical<Units::Temperature>(temp_old, aexp);

  //       temp_old_phy = (temp_old_phy * code_temperature).convert_to(Units::K());
  //       real_t beta   = get_beta_cu_comoving(temp_old_phy, code_volume_over_time, aexp);
  //       real_t alpha  = get_alpha_a_cu_comoving(temp_old_phy, code_volume_over_time, aexp);
  //       real_t alphab = get_alpha_b_cu_comoving(temp_old_phy, code_volume_over_time, aexp);
        
  //       // Compute new ionisation fraction
  //       xnew = solve_raphson_newton(x_old, alpha, alphab, beta, sigma_n_c, nH, N_new, dt_local);
       
  //       // Compute new N value (equation 5 from  Aubert & Teyssier 2008)
  //       //N_new = N_new - nH*(xnew-x_old)+ beta*nH*nH*(1.-xnew)*xnew*dt_local - alphab*nH*nH*xnew*xnew*dt_local ;
  //       N_new = (N_new + xnew*xnew*nH*nH *(alpha-alphab)) / ( 1 + dt_local * sigma_n_c * nH * (1-xnew) );
     
  //       // Avoid negative values
  //       if(N_new<0) N_new = small_erad;

  //       // Update fluxes
  //       real_t fact = 1.0 + sigma_n_c*nH*dt_local*(1-xnew); //fact is dimensionless
  //       FX_new = FX_old/fact;
  //       FY_new = FY_old/fact;
  //       FZ_new = FZ_old/fact;

  //       real_t F = sqrt(FX_new*FX_new + FY_new*FY_new + FZ_new*FZ_new);
  //       real_t Fred = F/(ctilde*N_new);

  //       if(Fred > 1.0){
  //         FX_new = FX_new/F*ctilde*N_new;
  //         FY_new = FY_new/F*ctilde*N_new;
  //         FZ_new = FZ_new/F*ctilde*N_new;
  //       }

  //       // Compute cooling/heating effects and derive new temperature

  //       // typical_energy is comoving
  //       // sigma_e_c comoving
  //       // heating_rate_cu_comoving might works by happenstance ?

  //       const real_t c_rate = cooling_rate_density_cu_comoving(temp_old_phy, nH, xnew, code_joule_volume_over_time, aexp);
  //       const real_t h_rate = heating_rate_cu_comoving(nH, xnew, N, sigma_n_c, sigma_e_c, typical_energy, code_energy, aexp);  // Here we use the non-updated N value

  //       const real_t coef = 2. * (h_rate - c_rate) * dt_local / (3.0 * nH * (1.0 + xnew) * kboltz_cu); // pas COMOBILE
  //       temp_new = FMAX((coef + temp_old) / (1.0 + xnew - x_old), 0.01);

       
  //       // Check if the temperature varies more than x%
  //       real_t temp_variation = abs(temp_new - temp_old) / abs(temp_old);

  //     if(temp_variation >= subcycling_frac_change){
  //         dt_local /= 2;
        
  //       }
  //       else{
  //         temp_old = temp_new;
  //         x_old = xnew;
  //         N = N_new;
  //         FX_old = FX_new;
  //         FY_old = FY_new;
  //         FZ_old = FZ_new;
          
  //         time_sum += dt_local;

  //         if(temp_variation < subcycling_frac_change/2)
  //             dt_local *= 2;

  //         // Adjust the last time step to not exceed the total time step
  //         if(time_sum + dt_local > dt)
  //           dt_local = dt - time_sum; 
  //       } 
  //         nb_iter++;

  //     } // end while

  //     // Update e_tot value

  //     // temp_new = Units::physical_to_supercomoving<Temperature>(temp_new_phy, aexp);

  //     // comobile
  //     real_t pressure_new = (gamma0 - 1.0) * 1.5 * nH*(1+xnew) * kboltz_cu * temp_new;
  //     e_tot_new = e_cin + pressure_new/(gamma0-1.0);

  //     // Store results
  //     Uout.at(iCell_Uout, VarIndex_Chem::Ie_rad) = (N_new * N_unit).convert_to(code_atom_density); 
  //     Uout.at(iCell_Uout, VarIndex_Chem::Ifx_rad) = FX_new;
  //     Uout.at(iCell_Uout, VarIndex_Chem::Ify_rad) = FY_new;
  //     Uout.at(iCell_Uout, VarIndex_Chem::Ifz_rad) = FZ_new;
  //     Uout.at(iCell_Uout, VarIndex_Chem::Irho_HII) = xnew * rho;
  //     Uout.at(iCell_Uout, VarIndex_Chem::Ie_tot) = e_tot_new;

  //     if((zreion>0)&&(xnew>0.5)){
  //       //record the reionization redshift
  //       real_t local_zreion = 1.0/aexp -1.0;
  //       Uout.at(iCell_Uout, VarIndex_Chem::Izreion) = local_zreion;
  //     }

  //   }
  // ); 
   // Compute xion mean
    real_t xion_mean = 0.;
    const int mpi_rank = foreach_cell.get_amr_mesh().getRank();
    auto communicator = foreach_cell.get_amr_mesh().getMpiComm();


    foreach_cell.reduce_cell("Compute xion_mean", Uout.getShape(),
      KOKKOS_LAMBDA(const ForeachCell::CellIndex& iCell, real_t & update_xion_mean)
    {
      auto size = cells.getCellSize(iCell);
      const real_t xion = Uout.at(iCell, Irho_HII)/Uout.at(iCell, Irho);
      update_xion_mean += xion * size[IX] * size[IY] * size[IZ];
    }, Kokkos::Sum<real_t>(xion_mean));

    const real_t Vtot = (xmax - xmin) * (ymax - ymin) * (zmax - zmin);
    communicator.MPI_Allreduce( &xion_mean, &xion_mean, 1, MpiComm::MPI_Op_t::SUM );
    xion_mean /= Vtot;
    scalar_data.set<real_t>("xion_mean", xion_mean);

    timers.get("SourceUpdate_Ionization_Chem").stop();
  }
};


} // namespace dyablo

FACTORY_REGISTER( dyablo::SourceUpdateFactory, 
                  dyablo::SourceUpdate_Ionization_Chem, 
                  "SourceUpdate_Ionization_Chem" );