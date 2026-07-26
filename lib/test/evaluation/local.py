from lib.test.evaluation.environment import EnvSettings

def local_env_settings():
    settings = EnvSettings()

    # Set your local paths here.

    settings.network_path = ''    # Where tracking networks are stored.
    settings.prj_dir = ''
    settings.result_plot_path = ''
    settings.results_path = ''    # Where to store tracking results
    settings.save_dir = ''
    settings.hsi_rgb_path = ''
    settings.hsi_path = ''
    settings.vis_path = ''
    settings.vis_frgb_path = ''
    settings.red_path = ''
    settings.red_frgb_path = ''
    settings.nir_path = ''
    settings.nir_frgb_path = ''

    settings.rankingvis_path = ''
    settings.rankingnir_path = ''
    settings.rankingrednir_path = ''

    return settings
