#include "InitialConditions_base.h"
#include "AnalyticalFormula.h"

#include "foreach_cell/ForeachCell.h"
#include "particles/ForeachParticle.h"

#include "states/State_forward.h"

#include "../cosmology/PhysicsConstants.h"
#include "../cosmology/grafic.h"


namespace dyablo {

class InitialConditions_cosmoPart : public InitialConditions {
  struct Data {
    ForeachCell &foreach_cell;
    ForeachParticle foreach_particle;
  } data;

  const int levelMin;
  int ndim;
  real_t xmin, xmax, ymin, ymax, zmin, zmax, gamma0;
  const real_t smallr;
  const real_t smallc;
  const real_t smallp;
  const real_t omegab;
  const std::string graficDir;
  grafic graficIC;
  int bx;

public:
  InitialConditions_cosmoPart(ConfigMap &configMap, ForeachCell &foreach_cell,
                              Timers &timers) :
    data({foreach_cell,ForeachParticle(foreach_cell.get_amr_mesh(), configMap)}),
    levelMin(configMap.getValue<int>("amr", "level_min", 5)),
    ndim(configMap.getValue<int>("mesh", "ndim", 3)),
    xmin(configMap.getValue<real_t>("mesh", "xmin", 0.0)),
    xmax(configMap.getValue<real_t>("mesh", "xmax", 1.0)),
    ymin(configMap.getValue<real_t>("mesh", "ymin", 0.0)),
    ymax(configMap.getValue<real_t>("mesh", "ymax", 1.0)),
    zmin(configMap.getValue<real_t>("mesh", "zmin", 0.0)),
    zmax(configMap.getValue<real_t>("mesh", "zmax", 1.0)),
    gamma0(configMap.getValue<real_t>("hydro", "gamma0", 1.4)),
    smallr(configMap.getValue<real_t>("hydro", "smallr", 1e-10)),
    smallc(configMap.getValue<real_t>("hydro", "smallc", 1e-10)),
    smallp(smallc * smallc / gamma0),
    omegab(configMap.getValue<real_t>("cosmology", "omegab", 1.0)),
    graficDir(configMap.getValue<std::string>("grafic", "inputDir", "data/IC/")),
    bx(configMap.getValue<int>("amr", "bx", 1.0))
  {
    if (ndim == 2)
      throw std::runtime_error(
          "Error ! Zeldovitch pancake test should only be run in 3D");

    // Reading the grafic initial conditions
    int l = int(log2(bx*pow(2, levelMin)));

    std::string graficPath = graficDir + std::to_string(l);
    std::cout << "GRAFIC : reading initial Conditions from " + graficPath << std::endl;
    graficIC.readdata(graficPath);

    // Print grafic header
    graficIC.printHeader();

    std::cout << "GRAFIC : setting up supercomoving units" << std::endl;
    graficIC.compute_supercomoving();
  }

  void init(UserData &U)
  {
    ForeachCell &foreach_cell         = data.foreach_cell;
    ForeachParticle &foreach_particle = data.foreach_particle;
    AMRmesh &pmesh                    = foreach_cell.get_amr_mesh();

    uint32_t ndim = pmesh.getDim();
    real_t gamma0 = this->gamma0;

    // Getting some info from the grafic header
    double H0 = graficIC.hdr.H0 * 1e3 / (1e6 * PARSEC); // Hubble constant (s-1)
    double rhoc = 3. * H0 * H0 / (8. * M_PI * NEWTON_G); // comoving critical density (kg/m3)
    double omegam  = graficIC.hdr.om;
    double omegav  = graficIC.hdr.ov;
    double omegab  = this->omegab;
    double astart  = graficIC.hdr.astart;
    double cosmo_z = 1. / astart - 1.;
    float dx       = graficIC.hdr.dx;
    int nx = graficIC.hdr.nx;
    int ny = graficIC.hdr.ny;
    int nz = graficIC.hdr.nz;
    double vstar = graficIC.cosmounits.vstar;
    double pstar = graficIC.cosmounits.pstar;
    real_t xmin = this->xmin;
    real_t xmax = this->xmax;
    real_t ymin = this->ymin;
    real_t ymax = this->ymax;
    real_t zmin = this->zmin;
    real_t zmax = this->zmax;
    real_t smallp = this->smallp;

    CosmoView kdens = graficIC.kdens;
    CosmoView kvelx = graficIC.kvelx;
    CosmoView kvely = graficIC.kvely;
    CosmoView kvelz = graficIC.kvelz;

    // let's assign a temperature (Recfast Calibration for Planck(+18?)
    float temp = 317.5 * (cosmo_z * cosmo_z) / (151.0 * 151.0);

    // Reallocate and fill U
    {
      using State_t = ConsHydroState;

      std::set<std::string> fields;
      {
        for (const auto &field_info : State_t::getFieldsInfo())
          fields.insert(field_info.name);
      }
      U.new_fields(fields);

      ForeachCell::CellMetaData cellmetadata = foreach_cell.getCellMetaData();

      const UserData::FieldAccessor Uout = U.getAccessor(State_t::getFieldsInfo());

      foreach_cell.foreach_cell( "InitialConditions_cosmoPart::fill_U", U.getShape(),
          KOKKOS_LAMBDA(const ForeachCell::CellIndex &iCell_U) {

            ForeachCell::CellMetaData::pos_t c = cellmetadata.getCellCenter(iCell_U);

            double x = c[IX];
            double y = c[IY];
            double z = c[IZ];

            // let's assign a very large temperature to prevent pressure issues
            // in low dens regions
            // float cosmo_temp = 1e4;  // 1e4
            int ix = x * nx;
            int iy = y * ny;
            int iz = z * nz;

            // Extract and convert data from the grafic cube
            float cosmo_density = kdens(ix, iy, iz);
            float cosmo_velx    = kvelx(ix, iy, iz);
            float cosmo_vely    = kvely(ix, iy, iz);
            float cosmo_velz    = kvelz(ix, iy, iz);

            // Physical baryon density in kg/m3
            float cosmo_rhob = (cosmo_density + 1.0) * omegab * rhoc / (astart * astart * astart);

            // Physical pressure
            double cosmo_pressure = (gamma0 - 1.0) * 1.5 * (cosmo_rhob * (1. - YHE) / PROTON_MASS * (1. + yHE)) * KBOLTZ * temp;

            real_t u  = cosmo_velx * 1e3 * astart / vstar;
            real_t v  = cosmo_vely * 1e3 * astart / vstar;
            real_t w  = cosmo_velz * 1e3 * astart / vstar;
            real_t u2 = u * u + v * v + w * w;

            real_t p = fmax(cosmo_pressure / pstar * (astart * astart * astart * astart * astart), smallp);

            ConsHydroState res;
            //State_t res;
            res.rho   = (cosmo_density + 1.0) * omegab / omegam;
            res.rho_u = u * res.rho;
            res.rho_v = v * res.rho;
            res.rho_w = w * res.rho;

            res.e_tot = res.rho * u2 / 2.0 + p / (gamma0 - 1.0);

            if (ndim == 2)
              setConservativeState<2>(Uout, iCell_U, res);
            else
              setConservativeState<3>(Uout, iCell_U, res);
          });
    }

    H0 = graficIC.hdr.H0;

    // Setting up particles

    int rank = GlobalMpiSession::get_comm_world().MPI_Comm_rank();

      enum VarIndex_particle{
        IVX, IVY, IVZ, IM
      };

    if (rank == 0)
    {
      U.new_ParticleArray("particles", graficIC.hdr.nx * graficIC.hdr.ny * graficIC.hdr.nz);
      U.new_ParticleAttribute("particles", "vx");
      U.new_ParticleAttribute("particles", "vy");
      U.new_ParticleAttribute("particles", "vz");
      U.new_ParticleAttribute("particles", "mass");

      const ForeachParticle::ParticleArray& P = U.getParticleArray("particles");

      const UserData::ParticleAccessor Pdata = U.getParticleAccessor("particles", 
                                              {{"vx", IVX}, 
                                               {"vy", IVY},
                                               {"vz", IVZ},
                                               {"mass", IM}});

      foreach_particle.foreach_particle( "InitialConditions_cosmoPart::set_pos",
          P, KOKKOS_LAMBDA(ParticleData::ParticleIndex iPart) {

            auto ddplus = [&](real_t a)
            {
              if (a <= 0.0)
                return 0.0;

              real_t eta = sqrt(omegam / a + omegav * a * a + 1.0 - omegam - omegav);
              return 2.5 / (eta * eta * eta);
            };

            auto dplus = [&](real_t a, real_t omegam, real_t omegav)
            {
              real_t eta =sqrt(omegam / a + omegav * a * a + 1.0 - omegam - omegav);

              // UGLY trapezoid rule integration
              const real_t Np = 1000;
              const real_t da = a / Np;
              real_t sum      = 0.0;
              for (int i = 0; i < Np; ++i)
              {
                sum += 0.5 * (ddplus(i * da) + ddplus((i + 1) * da));
              }

              sum *= da;

              return eta / a * sum;
            };

            auto dladt = [&](real_t a, real_t omegam, real_t omegav)
            {
              real_t eta = sqrt(omegam / a + omegav * a * a + 1.0 - omegam - omegav);
              return a * eta;
            };

            auto fomega = [&](real_t a, real_t omegam, real_t omegav)
            {
              if (omegam >= 1.0 && omegav <= 0.0)
                return 1.0;

              real_t omegak = 1.0 - omegam - omegav;
              real_t eta    = sqrt(omegam / a + omegav * a * a + omegak);
              return (2.5 / dplus(a, omegam, omegav) - 1.5 * omegam / a - omegak) / (eta * eta);
            };

            real_t vfact = fomega(astart, omegam, omegav) * H0 * dladt(astart, omegam, omegav) / astart;

            int iix = iPart % nx;
            int iiy = (iPart / nx) % ny;
            int iiz = (iPart / (nx * ny));

            double x = ((iix + 0.5) * dx + kvelx(iix, iiy, iiz) / vfact) / (nx * dx);
            x += ((x < xmin) - (x > xmax)) * 1.;
            P.pos(iPart, IX) = x;

            double y = ((iiy + 0.5) * dx + kvely(iix, iiy, iiz) / vfact) / (ny * dx);
            y += ((y < ymin) - (y > ymax)) * 1.;
            P.pos(iPart, IY) = y;

            double z =((iiz + 0.5) * dx + kvelz(iix, iiy, iiz) / vfact) / (nz * dx);
            z += ((z < zmin) - (z > zmax)) * 1.;
            P.pos(iPart, IZ) = z;

            Pdata.at(iPart, IVX) = kvelx(iix, iiy, iiz) * 1e3 * astart / vstar;
            Pdata.at(iPart, IVY) = kvely(iix, iiy, iiz) * 1e3 * astart / vstar;
            Pdata.at(iPart, IVZ) = kvelz(iix, iiy, iiz) * 1e3 * astart / vstar;
            Pdata.at(iPart, IM) = (1.0-omegab/ omegam) / (nx * ny * nz);

      //                   std::cout <<  P.pos(iPart, IX) << " " <<  P.pos(iPart, IY) << " "
      //       <<  P.pos(iPart, IZ) << " " << iiz << " " << iPart << " " <<
    //         graficIC.hdr.nx << " " << graficIC.hdr.ny << " " <<  graficIC.hdr.ny << " " << Pdata.at(iPart, IVX) << " " <<  Pdata.at(iPart, IVY) << " "<<  Pdata.at(iPart, IVZ) 
         //    << " " <<Pdata.at(iPart, IM)<< " " << omegam << std::endl;


          });
    }
    else
    {
      U.new_ParticleArray("particles",0);
      U.new_ParticleAttribute("particles", "vx");
      U.new_ParticleAttribute("particles", "vy");
      U.new_ParticleAttribute("particles", "vz");
      U.new_ParticleAttribute("particles", "mass");

    }


    U.distributeParticles("particles");
  }
};

} // namespace dyablo

FACTORY_REGISTER(dyablo::InitialConditionsFactory,
                 dyablo::InitialConditions_cosmoPart, "cosmoPart");
