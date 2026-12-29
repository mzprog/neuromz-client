/* commands.h — private to the commands' sources (commands.c, cmd_show.c,
 * cmd_generate.c, cmd_train.c): the short names of the
 * error helpers and the functions they share. */
#ifndef NMZ_CLI_COMMANDS_H
#define NMZ_CLI_COMMANDS_H

#include "client.h"

#define fail nmzci_fail
#define fail_hint nmzci_fail_hint
#define lib_fail nmzci_lib_fail
#define need_net nmzci_need_net

/* functions of commands.c shared between its files */
int64_t nmzci_argmax(const float *v, int64_t n);
int nmzci_parse_header_opt(const char *a, int *header);
int nmzci_parse_limit(int argc, char **argv, int *i, int64_t *limit);
int cmd_pack(nmzci_state *st, int argc, char **argv);
int cmd_show(nmzci_state *st, int argc, char **argv);
void nmzci_remember_data_source(nmzci_state *st, const char *spec);
int cmd_generate(nmzci_state *st, int argc, char **argv);
int nmzci_device_option(int argc, char **argv, int *i, const char **out);
int cmd_train(nmzci_state *st, int argc, char **argv);
int cmd_test(nmzci_state *st, int argc, char **argv);
int nmzci_predict_file(nmzci_state *st, int argc, char **argv);
int nmzci_read_numbers(int argc, char **argv, int *i, float *out, int64_t n, const char *what);

#endif
