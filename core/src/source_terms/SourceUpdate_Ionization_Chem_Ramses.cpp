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
  real_t subcycling_nitmax;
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
  using EnergyUnit = Units::Energy;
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

    real_t dt = scalar_data.get<real_t>("dt");
    real_t aexp = scalar_data.get<real_t>("aexp");
    dt = Units::supercomoving_to_physical<Units::Time>(dt, aexp);

    real_t sigma_n_c = this->sigma_n_c;  // Area * velocity = volume/time
    real_t sigma_e_c = this->sigma_e_c;  // Area * velocity = volume/time
    real_t typical_energy = this->typical_energy;
    real_t spawn_rate = this->spawn_rate_physical;

    real_t ctilde = this->c_rad;
    real_t small_erad = this->small_erad;

    real_t gamma0 = this->gamma0;
    real_t subcycling_frac_change = this->subcycling_frac_change;
    real_t subcycling_nitmax = this->subcycling_nitmax;

    real_t kboltz_cu_phys = Units::constant_to_code_units(Units::KBOLTZ());
    real_t kboltz_cu = kboltz_cu_phys;

    real_t proton_mass_cu = Units::constant_to_code_units(Units::PROTON_MASS());

    auto code_length = Units::code_units().getUnit<Units::Length>();
    auto N_unit = Units::atom() / (code_length*code_length*code_length); 
    auto code_atom_density = Units::code_units().getUnit<AtomDensity>();
    auto code_temperature = Units::code_units().getUnit<Units::Temperature>();
    Volume_over_time code_volume_over_time = Units::code_units().getUnit<Volume_over_time>();
    Joule_Volume_over_time code_joule_volume_over_time = Units::code_units().getUnit<Joule_Volume_over_time>();
    Joule_Volume_over_time_Temperature code_joule_volume_over_time_temperature = Units::code_units().getUnit<Joule_Volume_over_time_Temperature>();
    EnergyUnit code_energy = Units::code_units().getUnit<Units::Energy>();

    // --------------------------------------------------------------
    // ------------------------- Safeguards -------------------------
    // --------------------------------------------------------------

    // In code units
    
    real_t x_MIN = 1.e-8;
    real_t T_MIN = (0.01 * Units::K()).convert_to(code_temperature);
    real_t Np_MIN = small_erad; // Unit in the INI file is a bit weird art the moment
    real_t Fp_MIN = ctilde * Np_MIN;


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


      // ------------------------------------------------------------
      // ------------------- Load local variables -------------------
      // ------------------------------------------------------------

      // Local photon number density
      real_t N = (Uout.at(iCell_Uout, VarIndex_Chem::Ie_rad) * code_atom_density).convert_to(N_unit);
      N = Units::supercomoving_to_physical<PhotonDensity>(N, aexp);
      N = std::max(N, Np_MIN);
      real_t N_new = N;

      // Local Flux
      real_t FX_old = Units::supercomoving_to_physical<PhotonFlux>(Uout.at(iCell_Uout, VarIndex_Chem::Ifx_rad), aexp);
      real_t FY_old = Units::supercomoving_to_physical<PhotonFlux>(Uout.at(iCell_Uout, VarIndex_Chem::Ify_rad), aexp);
      real_t FZ_old = Units::supercomoving_to_physical<PhotonFlux>(Uout.at(iCell_Uout, VarIndex_Chem::Ifz_rad), aexp);
      real_t FX_new = FX_old;
      real_t FY_new = FY_old;
      real_t FZ_new = FZ_old;

      // Local ionisation fraction
      real_t x_old = Uout.at(iCell_Uout, VarIndex_Chem::Irho_HII)/Uout.at(iCell_Uout, VarIndex_Chem::Irho);
      x_old = std::min(std::max(x_old, x_MIN), 1.0);
      real_t xnew = x_old;

      // Local Gaz density
      real_t rho = Uout.at(iCell_Uout, VarIndex_Chem::Irho);

      // Derive pressure
      real_t e_tot = Uout.at(iCell_Uout, VarIndex_Chem::Ie_tot);
      real_t rho_u = Uout.at(iCell_Uout, VarIndex_Chem::Irho_vx);
      real_t rho_v = Uout.at(iCell_Uout, VarIndex_Chem::Irho_vy);
      real_t rho_w = Uout.at(iCell_Uout, VarIndex_Chem::Irho_vz);
      real_t e_cin = 0.5 * (rho_u*rho_u + rho_v*rho_v + rho_w*rho_w)/rho;
      real_t pressure = (e_tot - e_cin)*(gamma0-1.0);
      pressure = Units::supercomoving_to_physical<Units::Pressure>(pressure, aexp);

      real_t e_tot_new = e_tot;


      // Local atom number density
      rho = Units::supercomoving_to_physical<Units::Density>(rho, aexp);
      auto nH_u = rho / proton_mass_cu; // This assumes all gaz is made of Hydrogen. rho: m_cu/l_cu^3 and proton_mass_cu: m_cu
      real_t nH = nH_u; // Already in units of N_part


      // Derive temperature (comobile)
      real_t temp_old = pressure /( (gamma0 - 1.0) * 1.5 * nH*(1+x_old) * kboltz_cu);
      temp_old = std::max(temp_old, T_MIN);
      real_t temp_new = temp_old;

      // Local timeStep
      real_t dt_local = dt;
      real_t time_sum = 0;
      int nb_iter = 0;

      // local source (mass density of stars already in code units)
      real_t src_contrib = Uout.at(iCell_Uout, VarIndex_Chem::Isrc); // in code mass / volume
      src_contrib = Units::supercomoving_to_physical<Units::Density>(src_contrib, aexp);
      real_t stell_mass = src_contrib; // in code_units

      //current zreion value
      real_t zreion = Uout.at(iCell_Uout, VarIndex_Chem::Izreion);


      // -----------------------------------------------------------
      // ----------------- Thermochemistry subcyle -----------------
      // -----------------------------------------------------------

      // Sub-cycling. We stop when we reach the expected time step
      while( time_sum<dt && nb_iter <subcycling_nitmax){


        // ------------------------------------------------------------
        // -------------- Update photon density and flux --------------
        // ------------------------------------------------------------

        // Eqs. (A9) and (A10) of Rosdahl & al. (2013)

        // Increase the photons number density due to sources
        real_t deltaN = (spawn_rate * dt_local * stell_mass * code_atom_density).convert_to(N_unit);
        N_new = N + deltaN;   // mol/s/kg * s * kg/V => mol/V 

        real_t temp_old_phy = temp_old;
        temp_old_phy = (temp_old_phy * code_temperature).convert_to(Units::K());

        real_t beta   = get_beta_cu(temp_old_phy, code_volume_over_time, aexp);
        real_t alpha  = get_alpha_a_cu(temp_old_phy, code_volume_over_time, aexp);
        real_t alphab = get_alpha_b_cu(temp_old_phy, code_volume_over_time, aexp);

        // Compute new N value (equation 5 from  Aubert & Teyssier 2008)
        N_new = (N_new + x_old*x_old*nH*nH *(alpha-alphab)*dt_local) / ( 1 + dt_local * sigma_n_c * nH * (1-x_old) );

        // // Avoid negative values
        // if(N_new<0) N_new = Np_MIN;
        N_new = std::max(N_new,  Np_MIN);


        // Update fluxes
        real_t fact = 1.0 + sigma_n_c*nH*dt_local*(1-x_old); //fact is dimensionless
        FX_new = FX_old/fact;
        FY_new = FY_old/fact;
        FZ_new = FZ_old/fact;

        real_t F = sqrt(FX_new*FX_new + FY_new*FY_new + FZ_new*FZ_new);
        real_t Fred = F/(ctilde*N_new);

        if(Fred > 1.0){
          FX_new = FX_new/F*ctilde*N_new;
          FY_new = FY_new/F*ctilde*N_new;
          FZ_new = FZ_new/F*ctilde*N_new;
        }


        // ------------------------------------------------------------
        // -------------------- Update temperature --------------------
        // ------------------------------------------------------------

        // Eq. (A18) of Rosdahl & al. (2013)

        // Compute cooling/heating effects and derive new temperature

        const real_t c_rate = cooling_rate_density_cu_ramses(temp_old_phy, nH, x_old, code_joule_volume_over_time, aexp);
        const real_t h_rate = heating_rate_cu_ramses(nH, x_old, N_new, sigma_n_c, sigma_e_c, typical_energy, code_energy, aexp);  // Here we use the non-updated N value
        const real_t gradT_c_rate = gradT_cooling_rate_density_cu_ramses(temp_old_phy, nH, x_old, code_joule_volume_over_time_temperature, aexp);

        // gamma0 - 1 = 2/3
        const real_t coef = 2. * (h_rate - c_rate) * dt_local / (3.0 * nH * (1.0 + x_old) * kboltz_cu); 
        const real_t dcoef = 2. * (- gradT_c_rate) * dt_local / (3.0 * nH * (1.0 + x_old) * kboltz_cu); 

        temp_new = FMAX(temp_old + coef/(1.0 - dcoef), T_MIN); 


        // -----------------------------------------------------------
        // --------------------- Update hydrogen ---------------------
        // -----------------------------------------------------------

        // Eq. (A21) of Rosdahl & al. (2013)
        // Solve semi-implicitly on xHII 
        // R.h.s. is evaluated at xp=x(t+dt)
        // Temperature T in the r.h.s. is taken to be the result from the "Update temperature" from above
        // I.e. T = Tmu_new * mu_old where mu_old = 1/(1+x_old)

        real_t temp_new_phy = temp_new;
        temp_new_phy = (temp_new_phy * code_temperature).convert_to(Units::K());

        beta   = get_beta_cu(temp_new_phy, code_volume_over_time, aexp);
        alpha  = get_alpha_a_cu(temp_new_phy, code_volume_over_time, aexp);
        alphab = get_alpha_b_cu(temp_new_phy, code_volume_over_time, aexp);
        
        // a0 xp^2 + b0 xp - c0 = 0
        real_t a0 = beta*nH*dt_local + alpha*nH*dt_local; // > 0
        real_t b0 = 1.0 - beta*nH*dt_local + sigma_n_c*N_new*dt_local;
        real_t c0 = x_old + sigma_n_c*N_new*dt_local; // > 0

        // Discriminant is b0^2 + 4*a0*c0 > 0
        // Produit of roots is -c0/a0 < 0
        // Therefore, both roots are real and of opposite sign

        // Stable quadratic formula for both roots
        real_t xp1 = (-b0 - std::copysign(std::sqrt(b0*b0 + 4.0*a0*c0), b0)) / (2.0 * a0);
        real_t xp2 = -c0 / (a0 * xp1);

        // Take the positive root
        xnew = std::max(xp1, xp2);
        xnew = std::min(std::max(xnew, x_MIN), 1.0);


        // ------------------------------------------------------------
        // --------------------- Check variations ---------------------
        // ------------------------------------------------------------

        // Check if the temperature varies more than x% (given by subcycling_frac_change in the INI file)
        real_t temp_variation_lin = abs(coef) / abs(temp_old + T_MIN);
        real_t temp_variation = abs(temp_new - temp_old) / abs(temp_old + T_MIN);
        real_t x_variation = abs(xnew - x_old) / abs(x_old + x_MIN);
        real_t N_variation = abs(N_new - N) / abs(N + Np_MIN);
        // real_t FX_variation = abs(FX_new - FX_old) / abs(FX_old + Fp_MIN);
        // real_t FY_variation = abs(FY_new - FY_old) / abs(FY_old + Fp_MIN);
        // real_t FZ_variation = abs(FZ_new - FZ_old) / abs(FZ_old + Fp_MIN);

        real_t max_variation = temp_variation;
        max_variation = FMAX(max_variation, temp_variation_lin);
        max_variation = FMAX(max_variation, x_variation);
        max_variation = FMAX(max_variation, N_variation);
        // max_variation = FMAX(max_variation, FX_variation);
        // max_variation = FMAX(max_variation, FY_variation);
        // max_variation = FMAX(max_variation, FZ_variation);


      if(max_variation >= subcycling_frac_change){
          dt_local /= 2;
        
        }
        else{
          temp_old = temp_new;
          x_old = xnew;
          N = N_new;
          FX_old = FX_new;
          FY_old = FY_new;
          FZ_old = FZ_new;
          
          time_sum += dt_local;

          if(max_variation < subcycling_frac_change/2)
            dt_local *= 2;

          // Adjust the last time step to not exceed the total time step
          if(time_sum + dt_local > dt)
            dt_local = dt - time_sum; 
        } 
          nb_iter++;

      } // end while

      // comobile
      real_t pressure_new = (gamma0 - 1.0) * 1.5 * nH*(1+xnew) * kboltz_cu * temp_new;
      pressure_new = Units::physical_to_supercomoving<Units::Pressure>(pressure_new, aexp);
      e_tot_new = e_cin + pressure_new/(gamma0-1.0); // e_cin is already in comoving coordinates !!!!!

      // Store results
      Uout.at(iCell_Uout, VarIndex_Chem::Ie_rad) = Units::physical_to_supercomoving<PhotonDensity>((N_new * N_unit).convert_to(code_atom_density), aexp); 
      Uout.at(iCell_Uout, VarIndex_Chem::Ifx_rad) = Units::physical_to_supercomoving<PhotonFlux>(FX_new, aexp);
      Uout.at(iCell_Uout, VarIndex_Chem::Ify_rad) = Units::physical_to_supercomoving<PhotonFlux>(FY_new, aexp);
      Uout.at(iCell_Uout, VarIndex_Chem::Ifz_rad) = Units::physical_to_supercomoving<PhotonFlux>(FZ_new, aexp);
      Uout.at(iCell_Uout, VarIndex_Chem::Irho_HII) = Units::physical_to_supercomoving<Units::Density>(xnew * rho, aexp);
      Uout.at(iCell_Uout, VarIndex_Chem::Ie_tot) = e_tot_new;

      if((zreion<0)&&(xnew>0.5)){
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

 

    timers.get("SourceUpdate_Ionization_Chem_Ramses").stop();
  }
};


} // namespace dyablo

FACTORY_REGISTER( dyablo::SourceUpdateFactory, 
                  dyablo::SourceUpdate_Ionization_Chem_Ramses, 
                  "SourceUpdate_Ionization_Chem_Ramses" );