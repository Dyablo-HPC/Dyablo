#include "SourceUpdate_base.h"
#include "ionization/Ionization_utils.h"

#include <cmath>

namespace dyablo{

namespace{
  enum VarIndex_Chem{ Irho, Ie_tot, Irho_vx, Irho_vy, Irho_vz, Ie_rad, Ifx_rad, Ify_rad, Ifz_rad, Irho_HII, Izreion,Isrc };
}


/**
 * @brief Ionization 'Chem' source term
 */
class SourceUpdate_Ionization_Chem_Ramses : public SourceUpdate
{
private:
  ForeachCell& foreach_cell;
  Timers& timers;

  real_t gamma0;
  real_t subcycling_frac_change;
  int subcycling_nitmax;
  real_t spawn_rate_physical;
  real_t sigma_n_c;
  real_t sigma_e_c;
  real_t typical_energy;
  real_t small_erad;
  real_t c_rad;
  real_t temperature_bb;

  using Volume_over_time = decltype( Units::code_units().getUnit<Units::Volume>()/Units::code_units().getUnit<Units::Time>() );
  using Joule_Volume_over_time = decltype( Units::code_units().getUnit<Units::Energy>() * Units::code_units().getUnit<Units::Volume>()/Units::code_units().getUnit<Units::Time>() );
  using Joule_Volume_over_time_Temperature = decltype( Units::code_units().getUnit<Units::Energy>() * Units::code_units().getUnit<Units::Volume>()/Units::code_units().getUnit<Units::Time>() /Units::code_units().getUnit<Units::Temperature>() );
  using PhotonRate = decltype( Units::mol()/Units::s()/Units::kg());
  using PhotonDensity = decltype(Units::mol()/Units::m3());
  using AtomDensity = PhotonDensity;
  using PhotonFlux = decltype(Units::mol()/Units::m2()/Units::s());

  using Joule_over_Temperature = decltype( Units::code_units().getUnit<Units::Energy>() /Units::code_units().getUnit<Units::Temperature>() );
  real_t xmin,xmax,ymin,ymax,zmin,zmax;

public:
  SourceUpdate_Ionization_Chem_Ramses(
        ConfigMap& configMap,
        ForeachCell& foreach_cell,
        Timers& timers )
  : foreach_cell(foreach_cell),
    timers(timers),

    gamma0(configMap.getValue<real_t>("hydro", "gamma0", 1.666)),
    subcycling_frac_change(configMap.getValue<real_t>("rad", "subcycling_frac_change", 0.1)),
    subcycling_nitmax(configMap.getValue<int>("rad", "subcycling_nitmax", 1000)),
    spawn_rate_physical(configMap.getValue_in_code_unit<PhotonRate>("rad", "spawn_rate", 1e10)),  // photons/s/kg
    small_erad(configMap.getValue<real_t>( "rad", "small_erad", 1e-50 )),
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

    timers.get("SourceUpdate_Ionization_Chem_Ramses").start();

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


    // -------------------------------------------------------------
    // ------------------- Load global variables -------------------
    // -------------------------------------------------------------

    real_t dt_com = scalar_data.get<real_t>("dt");
    real_t aexp = scalar_data.get<real_t>("aexp");
    real_t dt = Units::supercomoving_to_physical<Units::Time>(dt_com, aexp);

    real_t sigma_n_c = this->sigma_n_c;  // Area * velocity = volume/time
    real_t sigma_e_c = this->sigma_e_c;  // Area * velocity = volume/time
    real_t typical_energy = this->typical_energy;
    real_t spawn_rate = this->spawn_rate_physical;

    real_t ctilde = this->c_rad;
    real_t small_erad = this->small_erad;

    real_t gamma0 = this->gamma0;
    // real_t subcycling_frac_change = this->subcycling_frac_change;
    int subcycling_nitmax = this->subcycling_nitmax;

    real_t kboltz_cu = Units::constant_to_code_units(Units::KBOLTZ());

    real_t proton_mass_cu = Units::constant_to_code_units(Units::PROTON_MASS());

    auto code_length = Units::code_units().getUnit<Units::Length>();
    auto code_time = Units::code_units().getUnit<Units::Time>();
    auto N_unit = Units::atom() / (code_length*code_length*code_length); 
    auto F_unit = Units::atom() / (code_length*code_length*code_time); 
    auto code_atom_density = Units::code_units().getUnit<AtomDensity>();
    auto code_photon_flux = Units::code_units().getUnit<PhotonFlux>();
    auto code_temperature = Units::code_units().getUnit<Units::Temperature>();
    auto code_volume_over_time = Units::code_units().getUnit<Volume_over_time>();
    auto code_joule_volume_over_time = Units::code_units().getUnit<Joule_Volume_over_time>();
    auto code_joule_volume_over_time_temperature = Units::code_units().getUnit<Joule_Volume_over_time_Temperature>();
    auto code_energy = Units::code_units().getUnit<Units::Energy>();


    // --------------------------------------------------------------
    // ------------------------- Safeguards -------------------------
    // --------------------------------------------------------------

    // In code units
    // Values taken either from the RAMSES code (ramses/rt/rt_cooling_module.f90) or the original Dyablo TC module
    
    // Floor values for each variables
    // Same role as smallr and smallp
    real_t x_MIN = 1.e-20;
    real_t T_MIN = (0.01 * Units::K()).convert_to(code_temperature);
    real_t Np_MIN = small_erad; //(1.e-30 * Units::atom()/Units::cm3()).convert_to(N_unit);

    // For stability of the variation checks
    real_t x_FM = 1.e-6;
    real_t T_FM = (0.1 * Units::K()).convert_to(code_temperature);
    real_t Np_FM = (1.e-13 * Units::atom()/Units::cm3()).convert_to(N_unit);
    real_t Fp_FM = ctilde * Np_FM;

    // Tolerence for each relative variations
    real_t x_FRAC = 0.10; // 10%
    real_t T_FRAC = 0.10; // 10%
    real_t Np_FRAC = 0.20; // 20%
    real_t Fp_FRAC = 0.50; // 50%

    real_t one_over_x_FRAC = 1.0/x_FRAC;
    real_t one_over_T_FRAC = 1.0/T_FRAC;
    real_t one_over_Np_FRAC = 1.0/Np_FRAC;
    real_t one_over_Fp_FRAC = 1.0/Fp_FRAC;


    // -------------------------------------------------------------
    // ---------------------- Loop over cells ----------------------
    // -------------------------------------------------------------

    ForeachCell::CellMetaData cells = foreach_cell.getCellMetaData();

    foreach_cell.foreach_cell( "SourceUpdate_Ionization_Chem_Ramses", Uout.getShape(), 
      KOKKOS_LAMBDA(const ForeachCell::CellIndex& iCell_Uout) 
    {
      [[maybe_unused]] auto size = cells.getCellSize(iCell_Uout);
      DYABLO_ASSERT_KOKKOS_DEBUG( size[IX] == size[IY] && size[IX] == size[IZ], "Only square cells supported" );
      real_t V = size[IX]*size[IY]*size[IZ];


      real_t N_com, N, N_new;
      real_t FX_old, FY_old, FZ_old, FX_old_com, FY_old_com, FZ_old_com, FX_new, FY_new, FZ_new, F, Fred;
      real_t xHII_old, xHII_new; 
      real_t rho_com, e_tot_com, rho_u_com, rho_v_com, rho_w_com, rho;
      real_t e_cin_com, e_tot_new_com, pressure_com, pressure, pressure_new, pressure_new_com;
      real_t nH;
      real_t temp_old, temp_new;
      real_t dt_local, time_sum;
      int nb_iter;
      real_t src_contrib_com, src_contrib, stell_mass;
      real_t zreion;
      real_t deltaN;
      real_t temp_old_phy, temp_new_phy;
      real_t alpha, alphab, beta;
      real_t fact;
      real_t c_rate, h_rate, gradT_c_rate;
      real_t coef, dcoef;
      real_t a0, b0, c0;
      real_t xHII_p1, xHII_p2;
      real_t temp_variation_lin, temp_variation, xHII_variation, N_variation;
      real_t FX_variation, FY_variation, FZ_variation, F_variation, max_variation;


      // ------------------------------------------------------------
      // ------------------- Load local variables -------------------
      // ------------------------------------------------------------

      // Local photon number density
      N_com = (Uout.at(iCell_Uout, VarIndex_Chem::Ie_rad) * code_atom_density).convert_to(N_unit);
      N = Units::supercomoving_to_physical<PhotonDensity>(N_com, aexp);
      N = std::max(N, Np_MIN);
      N_new = N;

      // Local Flux
      FX_old_com = (Uout.at(iCell_Uout, VarIndex_Chem::Ifx_rad) * code_photon_flux).convert_to(F_unit);
      FY_old_com = (Uout.at(iCell_Uout, VarIndex_Chem::Ify_rad) * code_photon_flux).convert_to(F_unit);
      FZ_old_com = (Uout.at(iCell_Uout, VarIndex_Chem::Ifz_rad) * code_photon_flux).convert_to(F_unit);
      FX_old = Units::supercomoving_to_physical<PhotonFlux>(FX_old_com, aexp);
      FY_old = Units::supercomoving_to_physical<PhotonFlux>(FY_old_com, aexp);
      FZ_old = Units::supercomoving_to_physical<PhotonFlux>(FZ_old_com, aexp);
      F = sqrt(FX_old*FX_old + FY_old*FY_old + FZ_old*FZ_old);
      Fred = F/(ctilde*N);
      if(Fred > 1.0){
        FX_old = FX_old/Fred;
        FY_old = FY_old/Fred;
        FZ_old = FZ_old/Fred;
      }
      FX_new = FX_old;
      FY_new = FY_old;
      FZ_new = FZ_old;

      // Local ionisation fraction
      xHII_old = Uout.at(iCell_Uout, VarIndex_Chem::Irho_HII)/Uout.at(iCell_Uout, VarIndex_Chem::Irho);
      xHII_old = std::min(std::max(xHII_old, x_MIN), 1.0);
      xHII_new = xHII_old;

      // Local Gaz density
      rho_com = Uout.at(iCell_Uout, VarIndex_Chem::Irho);

      // Derive pressure
      e_tot_com = Uout.at(iCell_Uout, VarIndex_Chem::Ie_tot);
      rho_u_com = Uout.at(iCell_Uout, VarIndex_Chem::Irho_vx);
      rho_v_com = Uout.at(iCell_Uout, VarIndex_Chem::Irho_vy);
      rho_w_com = Uout.at(iCell_Uout, VarIndex_Chem::Irho_vz);
      e_cin_com = 0.5 * (rho_u_com*rho_u_com + rho_v_com*rho_v_com + rho_w_com*rho_w_com)/rho_com;
      pressure_com = (e_tot_com - e_cin_com)*(gamma0-1.0);
      pressure = Units::supercomoving_to_physical<Units::Pressure>(pressure_com, aexp);

      // Local atom number density
      rho = Units::supercomoving_to_physical<Units::Density>(rho_com, aexp);
      nH = rho / proton_mass_cu; // This assumes all gaz is made of Hydrogen. rho: m_cu/l_cu^3 and proton_mass_cu: m_cu

      // Derive temperature (comobile)
      temp_old = pressure /( (gamma0 - 1.0) * 1.5 * nH*(1+xHII_old) * kboltz_cu);
      temp_old = std::max(temp_old, T_MIN);
      temp_new = temp_old;

      // Local timeStep
      dt_local = dt;
      time_sum = 0;
      nb_iter = 0;

      // Local source (mass density of stars already in code units)
      src_contrib_com = Uout.at(iCell_Uout, VarIndex_Chem::Isrc); // in code mass / volume
      src_contrib = Units::supercomoving_to_physical<Units::Density>(src_contrib_com, aexp);
      stell_mass = src_contrib; // in code_units

      // Current zreion value
      zreion = Uout.at(iCell_Uout, VarIndex_Chem::Izreion);


      // -----------------------------------------------------------
      // ----------------- Thermochemistry subcyle -----------------
      // -----------------------------------------------------------

      // Sub-cycling. We stop when we reach the expected time step
      while( time_sum<dt && nb_iter <subcycling_nitmax){

        max_variation = 0.0;


        // ------------------------------------------------------------
        // -------------- Update photon density and flux --------------
        // ------------------------------------------------------------

        // Eqs. (A9) and (A10) of Rosdahl & al. (2013)

        // Increase the photons number density due to sources
        deltaN = (spawn_rate * dt_local * stell_mass * code_atom_density).convert_to(N_unit);
        N_new = N + deltaN;   // mol/s/kg * s * kg/V => mol/V 

        temp_old_phy = (temp_old * code_temperature).convert_to(Units::K());
        alpha  = get_alpha_a_cu(temp_old_phy, code_volume_over_time, aexp);
        alphab = get_alpha_b_cu(temp_old_phy, code_volume_over_time, aexp);

        // Compute new N value (equation 5 from  Aubert & Teyssier 2008)
        N_new = (N_new + xHII_old*xHII_old*nH*nH *(alpha-alphab)*dt_local) / ( 1 + dt_local * sigma_n_c * nH * (1-xHII_old) );
        N_new = std::max(N_new,  Np_MIN); // Do we keep the negative value condition instead ?

        N_variation = abs(N_new - N) / abs(N + Np_FM) * one_over_Np_FRAC;
        if(N_variation >= 1.0){
          dt_local /= 2;
          continue;
        }
        max_variation = std::max(max_variation, N_variation);

        // Update fluxes
        fact = 1.0 + sigma_n_c*nH*dt_local*(1-xHII_old); //fact is dimensionless
        FX_new = FX_old/fact;
        FY_new = FY_old/fact;
        FZ_new = FZ_old/fact;

        F = sqrt(FX_new*FX_new + FY_new*FY_new + FZ_new*FZ_new);
        Fred = F/(ctilde*N_new);
        if(Fred > 1.0){
          FX_new = FX_new/Fred;
          FY_new = FY_new/Fred;
          FZ_new = FZ_new/Fred;
        }

        // This criterion seems to break the code's behaviour ?
        // FX_variation = abs(FX_new - FX_old) / abs(FX_old + Fp_FM);
        // FY_variation = abs(FY_new - FY_old) / abs(FY_old + Fp_FM);
        // FZ_variation = abs(FZ_new - FZ_old) / abs(FZ_old + Fp_FM);
        // F_variation = std::max(FX_variation, FY_variation);
        // F_variation = std::max(F_variation, FZ_variation) * one_over_Fp_FRAC;
        // if(F_variation >= 1.0){
        //   dt_local /= 2;
        //   continue;
        // }
        // max_variation = std::max(max_variation, F_variation);

        F_variation = std::sqrt(std::pow(FX_new - FX_old, 2.0) + std::pow(FY_new - FY_old, 2.0) + std::pow(FZ_new - FZ_old, 2.0)) / std::sqrt(FX_old*FX_old + FY_old*FY_old + FZ_old*FZ_old + Fp_FM*Fp_FM) 
        F_variation *= one_over_Fp_FRAC;
        if(F_variation >= 1.0){
          dt_local /= 2;
          continue;
        }
        max_variation = std::max(max_variation, F_variation);
        

        // ------------------------------------------------------------
        // -------------------- Update temperature --------------------
        // ------------------------------------------------------------

        // Eq. (A18) of Rosdahl & al. (2013)

        // Compute cooling/heating effects and derive new temperature
        c_rate = cooling_rate_density_cu_ramses(temp_old_phy, nH, xHII_old, code_joule_volume_over_time, aexp);
        h_rate = heating_rate_cu_ramses(nH, xHII_old, N_new, sigma_n_c, sigma_e_c, typical_energy, code_energy, aexp);  // Here we use the non-updated N value
        gradT_c_rate = gradT_cooling_rate_density_cu_ramses(temp_old_phy, nH, xHII_old, code_joule_volume_over_time_temperature, aexp);

        coef = (gamma0 - 1.0) * (h_rate - c_rate) * dt_local / (nH * (1.0 + xHII_old) * kboltz_cu); 
        dcoef = (gamma0 - 1.0) * (- gradT_c_rate) * dt_local / (nH * (1.0 + xHII_old) * kboltz_cu); 

        temp_new = FMAX(temp_old + coef/(1.0 - dcoef), T_MIN); 

        temp_variation_lin = abs(coef) / abs(temp_old + T_FM);
        temp_variation = abs(temp_new - temp_old) / abs(temp_old + T_FM);
        temp_variation = std::max(temp_variation, temp_variation_lin) * one_over_T_FRAC;
        if(temp_variation >= 1.0){
          dt_local /= 2;
          continue;
        }
        max_variation = std::max(max_variation, temp_variation);


        // -----------------------------------------------------------
        // --------------------- Update hydrogen ---------------------
        // -----------------------------------------------------------

        // Eq. (A21) of Rosdahl & al. (2013)
        // Solve semi-implicitly on xHII 
        // R.h.s. is evaluated at xp=x(t+dt)
        // Temperature T in the r.h.s. is taken to be the result from the "Update temperature" from above
        // I.e. T = Tmu_new * mu_old where mu_old = 1/(1+xHII_old)

        temp_new_phy = (temp_new * code_temperature).convert_to(Units::K());
        alpha  = get_alpha_a_cu(temp_new_phy, code_volume_over_time, aexp);
        beta   = get_beta_cu(temp_new_phy, code_volume_over_time, aexp);
        
        // a0 xp^2 + b0 xp - c0 = 0
        a0 = beta*nH*dt_local + alpha*nH*dt_local; // > 0
        b0 = 1.0 - beta*nH*dt_local + sigma_n_c*N_new*dt_local;
        c0 = xHII_old + sigma_n_c*N_new*dt_local; // > 0

        // Discriminant is b0^2 + 4*a0*c0 > 0
        // Produit of roots is -c0/a0 < 0
        // Therefore, both roots are real and of opposite sign

        // Stable quadratic formula for both roots
        xHII_p1 = (-b0 - std::copysign(std::sqrt(b0*b0 + 4.0*a0*c0), b0)) / (2.0 * a0);
        xHII_p2 = -c0 / (a0 * xHII_p1);

        // Take the positive root
        xHII_new = std::max(xHII_p1, xHII_p2);
        xHII_new = std::min(std::max(xHII_new, x_MIN), 1.0);

        xHII_variation = abs(xHII_new - xHII_old) / abs(xHII_old + x_FM) * one_over_x_FRAC;
        if(xHII_variation >= 1.0){
          dt_local /= 2;
          continue;
        }
        max_variation = std::max(max_variation, xHII_variation);
        

        // ------------------------------------------------------------
        // ------------------ Update local variables ------------------
        // ------------------------------------------------------------

        temp_old = temp_new;
        xHII_old = xHII_new;
        N = N_new;
        FX_old = FX_new;
        FY_old = FY_new;
        FZ_old = FZ_new;
        
        time_sum += dt_local;

        if(max_variation < 0.5)
          dt_local *= 2;

        // Adjust the last time step to not exceed the total time step
        if(time_sum + dt_local > dt)
          dt_local = dt - time_sum; 

        nb_iter++;

      } // end while

      // comobile
      pressure_new = (gamma0 - 1.0) * 1.5 * nH*(1+xHII_new) * kboltz_cu * temp_new;
      pressure_new_com = Units::physical_to_supercomoving<Units::Pressure>(pressure_new, aexp);
      e_tot_new_com = e_cin_com + pressure_new_com/(gamma0-1.0);

      // Store results
      Uout.at(iCell_Uout, VarIndex_Chem::Ie_rad) = Units::physical_to_supercomoving<PhotonDensity>((N_new * N_unit).convert_to(code_atom_density), aexp); 
      Uout.at(iCell_Uout, VarIndex_Chem::Ifx_rad) = Units::physical_to_supercomoving<PhotonFlux>((FX_new * F_unit).convert_to(code_photon_flux), aexp);
      Uout.at(iCell_Uout, VarIndex_Chem::Ify_rad) = Units::physical_to_supercomoving<PhotonFlux>((FY_new * F_unit).convert_to(code_photon_flux), aexp);
      Uout.at(iCell_Uout, VarIndex_Chem::Ifz_rad) = Units::physical_to_supercomoving<PhotonFlux>((FZ_new * F_unit).convert_to(code_photon_flux), aexp);
      Uout.at(iCell_Uout, VarIndex_Chem::Irho_HII) = Units::physical_to_supercomoving<Units::Density>(xHII_new * rho, aexp);
      Uout.at(iCell_Uout, VarIndex_Chem::Ie_tot) = e_tot_new_com;

      if((zreion<0)&&(xHII_new>0.5)){
        //record the reionization redshift
        real_t local_zreion = 1.0/aexp -1.0;
        Uout.at(iCell_Uout, VarIndex_Chem::Izreion) = local_zreion;
      }

    }
    ); 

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

    print("Iter=%d aexp=%lf xion=%lf\n", scalar_data.get<int>( "iter" ), aexp, xion_mean);

    timers.get("SourceUpdate_Ionization_Chem_Ramses").stop();
  }
};


} // namespace dyablo

FACTORY_REGISTER( dyablo::SourceUpdateFactory, 
                  dyablo::SourceUpdate_Ionization_Chem_Ramses, 
                  "SourceUpdate_Ionization_Chem_Ramses" );