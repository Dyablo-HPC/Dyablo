#define MAXITER 16
#define MAXJ 5

class friedmann{

 public:
  void setup_friedmann(double a1, double a2, double om, double ov, int n);
  void compute_friedmann();
  double ttilde2aexp(double ttilde);
  double aexp2ttilde(double aexp);

 private:
  
  double amin;
  double amax;
  double omegam;
  double omegav;
  int ntab;

  double* tab_aexp;
  double* tab_ttilde;
  double* tab_t;

};



// =====================================================================================
double faexp_tilde(double a, double om, double ov) {
    // For conversion between aexp and t_tilde
    return 1. / sqrt((1.0 - om - ov) * a * a * a * a + om * a * a * a + ov * a * a * a * a * a * a);
}

// =================================================================================
double integ_da_dt_tilde(double a, double b, double om, double ov, double tol)
{
    /* Romberg integration */
    double h, g0, fourj, gmax, error, g1;
    double g[MAXJ + 2];
    int nint;
    int i, j, jmax, k;
    double res;
    h = 0.5 * (b - a);
    gmax = h * (faexp_tilde(a, om, ov) + faexp_tilde(b, om, ov));
    g[1] = gmax;
    nint = 1;
    error = 1e20;
    i = 0;

    do {
        i++;

        if((i > MAXITER) || ((i > 5) && (fabs(error) < tol))) break;

        g0 = 0.;

        for(k = 1; k <= nint; k++) g0 += faexp_tilde(a + (k + k - 1) * h, om, ov);

        g0 = 0.5 * g[1] + h * g0;
        h = 0.5 * h;
        nint = nint + nint;
        jmax = (i < MAXJ ? i : MAXJ);
        fourj = 1.0;

        for(j = 1; j <= jmax; j++) {
            fourj = 4.0 * fourj;
            g1 = g0 + (g0 - g[j]) / (fourj - 1.0);
            g[j] = g0;
            g0 = g1;
        }

        if(fabs(g0) > tol) {
            error = 1.0 - gmax / g0;
        }

        else {
            error = gmax;
        }

        gmax = g0;
        g[jmax + 1] = g0;
    } while(1);

    res = g0;

    if((i > MAXITER) && (fabs(error) > tol)) {
        printf("ROMBINT FAILED TO CONVERGE integ=%e error=%e\n", res, error);
    }
    return res;
}
// =================================================================================

void friedmann::setup_friedmann(double a1, double a2, double om, double ov, int n){

  amin=a1;
  amax=a2;
  omegam=om;
  omegav=ov;
  ntab=n;

  tab_aexp=(double*)calloc(ntab,sizeof(double));
  tab_ttilde=(double*)calloc(ntab,sizeof(double));
}

// =================================================================================

void friedmann::compute_friedmann(){
  int i = 0;
  for(i = 0; i < ntab; i++) {
    tab_aexp[i] = amin + (amax - amin) / (ntab - 1) * i;
    tab_ttilde[i] = -0.5 * sqrt(omegam) * integ_da_dt_tilde(tab_aexp[i], 1.0, omegam, omegav, 1e-8);
  }
} 


// =================================================================================
double friedmann::ttilde2aexp(double ttilde){
    int iloc = 1;

    while(ttilde > tab_ttilde[iloc]) {
        iloc++;
    }

    return tab_aexp[iloc - 1] + (ttilde - tab_ttilde[iloc - 1]) * (tab_aexp[iloc] - tab_aexp[iloc - 1]) / (tab_ttilde[iloc] - tab_ttilde[iloc - 1]);

}

// =================================================================================
double friedmann::aexp2ttilde(double aexp){

 return  -0.5 * sqrt(omegam) * integ_da_dt_tilde(aexp, 1.0, omegam, omegav, 1e-8);
}

