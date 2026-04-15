#include "InitialConditions_base.h"
#include "foreach_cell/ForeachCell.h"
#include "utils/io/FortranBinaryReader.h"
#include "utils/units/Units.h"
#include "refine_condition/RefineCondition.h"
#include "mpi/GhostCommunicator.h"

namespace dyablo {

  enum VarIndex_hydro { ID, IE, IU, IV, IW, IDR, IUR, IVR, IWR, Irho_HII, Izreion, Isrc };

  class InitialConditions_grafic_zoom : public InitialConditions {

    struct grafic_header {
      int32_t nx, ny, nz;
      float dx;
      float xo, yo, zo;
      float astart;
      float om, ov, H0;
    };

private:
  ForeachCell& foreach_cell;
  Timers& timers;
  std::unique_ptr<RefineCondition> refine_condition;
  std::vector<std::string> grafic_dirs;
  uint32_t level_zoom_min, level_zoom_max;
  real_t gamma0;
  real_t smallp, omegab;
  real_t xe_start;
  real_t xmin, ymin, zmin;
  real_t astart, H0, rhoc, temp;

public:

InitialConditions_grafic_zoom(
    ConfigMap& configMap,
    ForeachCell& foreach_cell,
    Timers& timers)
    : foreach_cell(foreach_cell),
      timers(timers),
      refine_condition(
          RefineConditionFactory::make_instance(
              configMap.getValue<std::string>("amr", "markers_kernel", "RefineCondition_zoom"),
              configMap, foreach_cell, timers)),
      grafic_dirs(configMap.getValue<std::vector<std::string>>("grafic", "zoom_dirs", {})),
      level_zoom_min(configMap.getValue<uint32_t>("zoom", "level_zoom_min", 2)),
      level_zoom_max(configMap.getValue<uint32_t>("zoom", "level_zoom_max", 3)),
      gamma0(configMap.getValue<real_t>("hydro", "gamma0", 1.4)),
      smallp(configMap.getValue<real_t>("hydro", "smallp", 1e-10)),
      omegab(configMap.getValue<real_t>("cosmology", "omegab", 0.049)),
      xe_start(configMap.getValue<real_t>("rad", "xe_start", 1.2e-3)),
      xmin( configMap.getValue<real_t>("mesh", "xmin", 0.0) ),
      ymin( configMap.getValue<real_t>("mesh", "ymin", 0.0) ),
      zmin( configMap.getValue<real_t>("mesh", "zmin", 0.0) ),
      astart( configMap.getValue<real_t>("cosmology", "astart", 0.0) ),
      H0( configMap.getValue<real_t>("cosmology", "H0", 0.0) )
{
    real_t four_pi_G = configMap.getValue<real_t>("gravity", "4_Pi_G", 4 * M_PI * Units::constant_to_code_units(Units::NEWTON_G()));
    this->rhoc = (3. * H0 * H0 / (2 * four_pi_G));

    real_t cosmo_z = 1. / this->astart - 1.;
    auto temp_u = 317.5 * Units::Kelvin() * (cosmo_z * cosmo_z) / (151.0 * 151.0);
    this->temp = temp_u.convert_to(Units::code_units().getUnit<Units::Temperature>());
}

void init(UserData& U) {

    // 1. Refine grid with different levels
    refine_mesh(U);

    // 2. Realloc fields
    U.backup_and_realloc();

    // 3. Fill grid with grafic data
    fill_hydro_fields(U);
}

void fill_hydro_fields(UserData& U) {

    UserData::FieldAccessor Uinout = U.getAccessor({
        {"rho", ID},
        {"e_tot", IE},
        {"rho_vx", IU},
        {"rho_vy", IV},
        {"rho_vz", IW},
        {"e_rad", IDR},
        {"fx_rad", IUR},
        {"fy_rad", IVR},
        {"fz_rad", IWR},
        {"rho_HII", Irho_HII},
        {"zreion", Izreion},
        {"src", Isrc},
    });

  ForeachCell::CellMetaData cellmetadata = foreach_cell.getCellMetaData();
  real_t gamma0 = this->gamma0;
  real_t omegab = this->omegab;
  real_t astart = this->astart;
  real_t smallp = this->smallp;
  real_t xe_start = this->xe_start;
  real_t xmin = this->xmin;
  real_t ymin = this->ymin;
  real_t zmin = this->zmin;
  real_t rhoc = this->rhoc;
  real_t temp = this->temp;

  auto grafic_vel = Units::km() / Units::s();
  auto code_density = Units::code_units().getUnit(Units::kg() / Units::m3());
  auto code_vel = Units::code_units().getUnit(grafic_vel);
  auto code_pressure = Units::code_units().getUnit(Units::Pa());
  auto code_length = Units::code_units().getUnit(Units::m());

  for (const std::string &grafic_dir : grafic_dirs) {

    Kokkos::View<float***, Kokkos::LayoutLeft> grafic_rho;
    Kokkos::View<float***, Kokkos::LayoutLeft> grafic_vx;
    Kokkos::View<float***, Kokkos::LayoutLeft> grafic_vy;
    Kokkos::View<float***, Kokkos::LayoutLeft> grafic_vz;

    int nx, ny, nz;
    real_t dx;

    // Read grafic data
    read_grafic_field(grafic_dir + "/ic_deltab", grafic_rho, nx, ny, nz, dx);
    read_grafic_field(grafic_dir + "/ic_velbx",  grafic_vx,  nx, ny, nz, dx);
    read_grafic_field(grafic_dir + "/ic_velby",  grafic_vy,  nx, ny, nz, dx);
    read_grafic_field(grafic_dir + "/ic_velbz",  grafic_vz,  nx, ny, nz, dx);

    dx = (dx * Units::Mpc()).convert_to(code_length);

    printf("Filling mesh with grafic %s, nx=%d, dx=%f\n", grafic_dir.c_str(), nx, dx);

    foreach_cell.foreach_cell("InitialConditions_grafic_zoom::fill", Uinout.getShape(),
      KOKKOS_LAMBDA(const ForeachCell::CellIndex& iCell) {

        auto c = cellmetadata.getCellCenter(iCell);
        auto s = cellmetadata.getCellSize(iCell);

        // Update cell when its size matches the grafic resolution
        if (fabs(s[IX]-dx) < 1e-10 ) {

            uint32_t ix = (c[IX] - xmin) / s[IX];
            uint32_t iy = (c[IY] - ymin) / s[IY];
            uint32_t iz = (c[IZ] - zmin) / s[IZ];

            real_t cosmo_contrast = grafic_rho(ix % nx, iy % ny, iz % nz);
            real_t cosmo_velx = grafic_vx(ix % nx, iy % ny, iz % nz);
            real_t cosmo_vely = grafic_vy(ix % nx, iy % ny, iz % nz);
            real_t cosmo_velz = grafic_vz(ix % nx, iy % ny, iz % nz);

            real_t u = (cosmo_velx * grafic_vel).convert_to(code_vel) * astart;
            real_t v = (cosmo_vely * grafic_vel).convert_to(code_vel) * astart;
            real_t w = (cosmo_velz * grafic_vel).convert_to(code_vel) * astart;

            real_t u2 = u * u + v * v + w * w;

            real_t rho = omegab * (cosmo_contrast + 1.0) * rhoc;
            real_t rho_u = rho * u;
            real_t rho_v = rho * v;
            real_t rho_w = rho * w;

            auto cosmo_rhob = rho / (astart * astart * astart) * code_density;
            auto cosmo_pressure_u = (gamma0 - 1.0) * 1.5 * (cosmo_rhob / Units::PROTON_MASS()) * Units::KBOLTZ() * (temp * Units::Kelvin());
            real_t cosmo_pressure = cosmo_pressure_u.convert_to(code_pressure);
            real_t p = fmax(cosmo_pressure * (astart * astart * astart * astart * astart), smallp);
            real_t e_tot = rho * u2 / 2.0 + p / (gamma0 - 1.0);

            Uinout.at(iCell, ID) = rho;
            Uinout.at(iCell, IE) = e_tot;
            Uinout.at(iCell, IU) = rho_u;
            Uinout.at(iCell, IV) = rho_v;
            Uinout.at(iCell, IW) = rho_w;

            Uinout.at(iCell, IDR) = 1e-50;
            Uinout.at(iCell, IUR) = 0.0;
            Uinout.at(iCell, IVR) = 0.0;
            Uinout.at(iCell, IWR) = 0.0;
            Uinout.at(iCell, Irho_HII) = xe_start * rho;
            Uinout.at(iCell, Izreion) = -1000.0;
            Uinout.at(iCell, Isrc) = 0.0;  
        }

    });
  }

   // modify ghosts (as in InitialConditions_analytical)
  int ghost_count = std::min({U.getShape().bx, U.getShape().by, (uint32_t)4});
  GhostCommunicator ghost_comm(foreach_cell.get_amr_mesh(), U.getShape(), ghost_count);
  ghost_comm.exchange_ghosts(Uinout);
}


void read_grafic_field(const std::string& filename, Kokkos::View<float***, Kokkos::LayoutLeft>& field, 
 int& nx, int& ny, int& nz, real_t& dx) {
    std::ifstream grafic_file(filename, std::ios::in | std::ios::binary);
    DYABLO_ASSERT_HOST_RELEASE(grafic_file, "Could not open grafic file: `" + filename + "`");

    grafic_header header;
    FortranBinaryReader::read_record(grafic_file, &header, 1);

    nx = header.nx;
    ny = header.ny;
    nz = header.nz;
    dx = header.dx;

    field = Kokkos::View<float***, Kokkos::LayoutLeft>("field", nx, ny, nz);
    auto field_host = Kokkos::create_mirror_view(field);
    for (uint32_t z = 0; z < (uint32_t)nz; z++) {
        FortranBinaryReader::read_record(grafic_file, &field_host(0, 0, z), nx * ny);
    }
    Kokkos::deep_copy(field, field_host);
}

void refine_mesh(UserData& U) {

    if (this->refine_condition) {

      int cpt = 0;

      for (uint8_t level=level_zoom_min; level<=level_zoom_max; level++){

        ScalarSimulationData scalar_data;
        scalar_data.set<int>("zoom_radius_index", cpt);

        refine_condition->mark_cells(U, scalar_data);

        AMRmesh& pmesh = foreach_cell.get_amr_mesh();
        pmesh.adapt();

        pmesh.loadBalance();
        cpt++;
      }
    }
}

};

} // namespace dyablo

FACTORY_REGISTER(dyablo::InitialConditionsFactory,
                 dyablo::InitialConditions_grafic_zoom,
                 "grafic_zoom");