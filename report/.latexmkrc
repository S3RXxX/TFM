# latexmk configuration: `latexmk main.tex` builds build/main.pdf with pdfLaTeX + biber.
use File::Path qw(make_path);

$pdf_mode = 1;
$out_dir = 'build';
$bibtex_use = 2;

# \include writes one .aux file per chapter, in the same sub-folder as the chapter.
# pdfLaTeX cannot create those folders inside build/, so create them here.
foreach my $dir (glob('chapters/* appendices/*')) {
    make_path("$out_dir/$dir") if -d $dir;
}
