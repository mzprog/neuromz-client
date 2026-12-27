/* print.c — what the program prints itself around the library's views: the symbols (Unicode or, with
 * --ascii, ASCII), the rule between sections, and the views' lines to standard output. Every value of a pass
 * with its formula, a text model's gates and attention and a matrix are the library's views (nmz_explain_*),
 * which a server makes the same way for its models. */
#include "client.h"
#include "ctx.h"

#include <stdio.h>


void nmzci_print_set_ascii(int ascii) { CX->ascii = ascii; }
int nmzci_print_is_ascii(void) { return CX->ascii; }
const char *nmzci_sym(const char *utf8, const char *ascii) { return CX->ascii ? ascii : utf8; }

void nmzci_print_rule(void) {
    nmzci_puts(CX->ascii ? "------------------------------------------------------------------------"
                 : "────────────────────────────────────────────────────────────────────────");
}

void nmzci_print_line(const char *line, void *user) {
    (void)user;
    nmzci_puts(line);
}

nmz_explain_opts nmzci_explain_opts(void) {
    nmz_explain_opts o = nmz_explain_defaults();
    o.ascii = CX->ascii;
    o.legend = nmzci_explain();
    o.full = nmzci_full();
    if (o.full) o.max_rows = o.max_terms = 0;
    return o;
}
