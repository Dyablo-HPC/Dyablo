#include "grafic.h"

/**
 * Reading of the grafic header
*/
void grafic::readHeader(std::string fileName){
  int32_t tag;
  fstream gfile ;
  
  gfile.open(fileName, ios::in|ios::binary);

  if (gfile.is_open()) {
    gfile.read((char*)&tag,sizeof(tag));
    gfile.read((char*)&hdr,sizeof(hdrparam));
    gfile.read((char*)&tag,sizeof(tag));   
    gfile.close();
  }
    else{
        throw std::invalid_argument( "Error while opening file " + fileName);
  } 
}


/**
 *  Compute supercomoving star units
*/
void grafic::compute_supercomoving(){

  // Some conversion factors to implement the supercomoving variables
  double cosmo_H0 = hdr.H0 * 1e3 / (1e6*PARSEC); // Hubble constant (s-1)
  double cosmo_rhoc = 3.* cosmo_H0 * cosmo_H0 / (8.*M_PI * NEWTON_G); // comoving critical density (kg/m3)
  double cosmo_om=hdr.om;
  //float cosmo_aexp=hdr.astart;

  // supercomoving units
  cosmounits.rstar = hdr.nx * hdr.dx * (1e6 * PARSEC); // box size in m                               
  cosmounits.rhostar = cosmo_rhoc * cosmo_om;
  cosmounits.tstar = 2. / cosmo_H0 / sqrt(cosmo_om); // sec
  cosmounits.vstar = cosmounits.rstar / cosmounits.tstar; //m/s
  cosmounits.pstar = cosmounits.rhostar * cosmounits.vstar * cosmounits.vstar;
  printf("vstar=%f\n", cosmounits.vstar);
}


/**
 * Reading grafic file
*/
void grafic::readFile(std::string fileName, CosmoView& kview){  
  fstream gfile;

  auto kview_host = create_mirror_view(kview);

  gfile.open(fileName, ios::in|ios::binary);
  if (gfile.is_open()) {
    int32_t tag;

    gfile.read((char*)&tag,sizeof(tag));
    gfile.read((char*)&hdr,sizeof(hdrparam));
    gfile.read((char*)&tag,sizeof(tag));

    for(int iz=0;iz<hdr.nz;iz++){
      gfile.read((char*)&tag,sizeof(tag));
      gfile.read((char*)(&kview_host(0,0,iz)),sizeof(float)*hdr.nx*hdr.ny);
      gfile.read((char*)&tag,sizeof(tag));
    }   
    gfile.close();

    // Copy (dest, source)
    deep_copy(kview, kview_host);
  }
  else{
        throw std::invalid_argument( "Error while opening file " + fileName);
  }
}


/**
 * Reading grafic files and filling data structures
 */
void grafic::readdata(std::string inputDir){

  // Initialize kokkos views
  readHeader(inputDir+ "/ic_deltab");
  kdens =  CosmoView("kdens", hdr.nx, hdr.ny, hdr.nz);
  kvelx =  CosmoView("kvelx", hdr.nx, hdr.ny, hdr.nz);
  kvely =  CosmoView("kvely", hdr.nx, hdr.ny, hdr.nz);
  kvelz =  CosmoView("kvelz", hdr.nx, hdr.ny, hdr.nz);

  // Read density and velocity files
  readFile(inputDir + "/ic_deltab", kdens);
  readFile(inputDir + "/ic_velbx", kvelx);
  readFile(inputDir + "/ic_velby", kvely);
  readFile(inputDir + "/ic_velbz", kvelz);

  levelx = getLevel(hdr.nx);
  levely = getLevel(hdr.ny);  
  levelz = getLevel(hdr.nz);  
}


/**
 * Setup cosmo times
*/
void grafic::setup_cosmotime(){
  cosmotime.setup_friedmann(hdr.astart*0.95, 1.05, hdr.om, hdr.ov, 262144);
}

/**
 * Print header
*/
void grafic::printHeader(){

 std::cout << "GRAFIC : header " << std::endl 
           << "nx = " << hdr.nx << std::endl
           << "ny = " << hdr.ny << std::endl
           << "nz = " << hdr.nz << std::endl
           << "levelx = " << levelx << std::endl
           << "levely = " << levely << std::endl
           << "levelz = " << levelz << std::endl
           << "x0 = " << hdr.xo << std::endl
           << "y0 = " << hdr.yo << std::endl
           << "z0 = " << hdr.zo << std::endl
           << "dx = " << hdr.dx << std::endl
           << "astart = " << hdr.astart << std::endl
           << "H0 = " << hdr.H0 << std::endl
           << "om = " << hdr.om << std::endl
           << "ov = " << hdr.ov << std::endl
           << "##########################" << std::endl;
}


/**
 * Get the power of a given number
*/
int grafic::getLevel(int n){
    
    int level = 0;

    if(n>0)
    {
        while(n%2 == 0)
        {
            n/=2;
            level++;
        }

}
    return level;
}
