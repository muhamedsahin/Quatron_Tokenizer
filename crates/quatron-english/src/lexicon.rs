//! Elle derlenmiş İngilizce sözlük tabloları (`en-lex-v1`).
//!
//! * **Kapalı sınıf** (belirleyici, zamir, edat, bağlaç, parçacık, yardımcı fiil, sık zarf/ünlem):
//!   kaba UPOS ya da belirsizlik sınıfı + zamir/artikel özellikleri.
//! * **Düzensiz paradigmalar**: fiil (`went → go`, `written → write`), isim (`children → child`,
//!   `criteria → criterion`, değişmez `sheep`), derece (`better → good/well`). Yüzey baytları asla
//!   değişmez; tablo yalnız çözümleme üretir.
//! * **Açık sınıf tohumları**: fiil, isim, sıfat, zarf listeleri; isim/fiil homografları
//!   (`record`, `flies`, `march`). Bir lemma birden çok sınıftaysa çözümleme `Ambiguous` olur.
//! * **Aylar/günler**: `March/march`, `May/may`, `August/august` ayrı adaylarla tutulur.
//!
//! Tablolar derleme zamanında sabit metindir; ilk kullanımda bir kez ayrıştırılır. Sürüm ve özet
//! ([`lexicon_hash`]) plan özetine girer.

use crate::hash::Digest;
use crate::registry::{pos, pron, vf};
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::OnceLock;

pub const LEXICON_VERSION: &str = "en-lex-v1";

/// Açık sınıf bitleri.
pub mod cls {
    pub const N: u8 = 1;
    pub const V: u8 = 2;
    pub const A: u8 = 4;
    pub const R: u8 = 8;
}

/// Yardımcı fiil türü.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuxKind {
    Be,
    Have,
    Do,
    Modal,
}

/// Yardımcı fiil biçimi.
#[derive(Clone, Copy, Debug)]
pub struct Aux {
    pub lemma: &'static str,
    pub kind: AuxKind,
    pub vf: u8,
    pub past: bool,
}

/// Kapalı sınıf girdisi.
#[derive(Clone, Copy, Debug)]
pub struct Closed {
    pub pos: u8,
    pub pron: u8,
    /// Kişi/sayı/biçim belirsiz (`you`, `it`, `her`).
    pub pron_amb: bool,
}

/// Düzensiz fiil biçimi: lemma + biçim (`vf::*`).
#[derive(Clone, Debug)]
pub struct IrrVerb {
    pub lemma: &'static str,
    pub vf: u8,
}

/// Düzensiz isim biçimi.
#[derive(Clone, Debug)]
pub struct IrrNoun {
    pub lemma: &'static str,
    pub plural: bool,
    /// Sayı yüzeyden çözülemez (`sheep`, `series`).
    pub invariant: bool,
}

/// Düzensiz derece biçimi: lemma (ilk aday) + derece (`degree::*`).
#[derive(Clone, Debug)]
pub struct IrrDegree {
    pub lemma: &'static str,
    pub degree: u8,
    pub pos: u8,
}

// ---------------------------------------------------------------------------
// Ham tablolar
// ---------------------------------------------------------------------------

/// `sözcük:ETİKET[:zamir]` — zamir kodu `kişi sayı biçim` (`1sn`, `2xb` …): kişi `0..3`, sayı
/// `s`/`p`/`x`(belirsiz)/`-`, biçim `n`om `a`cc `d`(iyelik belirleyici) `p`(iyelik zamiri)
/// `r`efl `D`em `w`h `b`(nom|acc belirsiz) `q`(det|pron belirsiz) `h`(acc|det belirsiz) `T`(belirli artikel) `I`(belirsiz artikel).
const CLOSED: &str = "\
the:DET:0-T a:DET:0sI an:DET:0sI \
this:DET_PRON:3sD that:DET_PRON_SCONJ:3sD these:DET_PRON:3pD those:DET_PRON:3pD \
i:PRON:1sn me:PRON:1sa my:DET:1sd mine:PRON:1sp myself:PRON:1sr \
we:PRON:1pn us:PRON:1pa our:DET:1pd ours:PRON:1pp ourselves:PRON:1pr \
you:PRON:2xb your:DET:2xd yours:PRON:2xp yourself:PRON:2sr yourselves:PRON:2pr \
he:PRON:3sn him:PRON:3sa his:DET_PRON:3sq himself:PRON:3sr \
she:PRON:3sn her:DET_PRON:3sh hers:PRON:3sp herself:PRON:3sr \
it:PRON:3sb its:DET:3sd itself:PRON:3sr \
they:PRON:3pn them:PRON:3pa their:DET:3pd theirs:PRON:3pp themselves:PRON:3pr themself:PRON:3sr \
oneself:PRON:3sr \
who:PRON:0-w whom:PRON:0-w whose:DET_PRON:0-w which:DET_PRON:0-w what:DET_PRON:0-w \
whatever:DET_PRON:0-w whichever:DET_PRON:0-w whoever:PRON:0-w whomever:PRON:0-w \
someone:PRON:3s- somebody:PRON:3s- something:PRON:3s- anyone:PRON:3s- anybody:PRON:3s- anything:PRON:3s- \
everyone:PRON:3s- everybody:PRON:3s- everything:PRON:3s- nobody:PRON:3s- nothing:PRON:3s- none:PRON:3x- \
each:DET_PRON every:DET either:DET_PRON neither:DET_PRON both:DET_PRON all:DET_PRON some:DET_PRON any:DET_PRON \
many:DET_PRON much:DET_PRON few:DET_PRON several:DET_PRON such:DET no:DET another:DET_PRON enough:DET_PRON \
own:ADJ other:ADJ others:PRON:3p- \
of:ADP in:ADP_ADV on:ADP_ADV at:ADP by:ADP_ADV for:ADP_SCONJ with:ADP from:ADP to:PART_ADP into:ADP onto:ADP upon:ADP \
about:ADP_ADV above:ADP_ADV across:ADP_ADV after:ADP_SCONJ against:ADP along:ADP_ADV among:ADP amongst:ADP around:ADP_ADV \
before:ADP_SCONJ behind:ADP_ADV below:ADP_ADV beneath:ADP beside:ADP besides:ADP_ADV between:ADP beyond:ADP_ADV \
despite:ADP down:ADP_ADV during:ADP except:ADP_SCONJ inside:ADP_ADV near:ADP_ADV off:ADP_ADV out:ADP_ADV outside:ADP_ADV \
over:ADP_ADV past:ADP_ADV per:ADP since:ADP_SCONJ through:ADP_ADV throughout:ADP_ADV till:ADP_SCONJ toward:ADP towards:ADP \
under:ADP_ADV underneath:ADP_ADV unlike:ADP until:ADP_SCONJ up:ADP_ADV via:ADP within:ADP_ADV without:ADP versus:ADP vs:ADP \
amid:ADP amidst:ADP alongside:ADP_ADV atop:ADP like:VERB_ADP unto:ADP whilst:SCONJ \
and:CCONJ or:CCONJ nor:CCONJ but:CCONJ yet:ADV_SCONJ plus:CCONJ \
because:SCONJ although:SCONJ though:SCONJ while:SCONJ whereas:SCONJ if:SCONJ unless:SCONJ whether:SCONJ lest:SCONJ \
than:ADP_SCONJ as:ADP_SCONJ so:ADV_SCONJ once:ADV_SCONJ whenever:SCONJ wherever:SCONJ \
not:PART \
when:ADV_SCONJ where:ADV_SCONJ why:ADV how:ADV_SCONJ there:PRON_ADV here:ADV then:ADV now:ADV \
also:ADV very:ADV too:ADV just:ADV only:ADV even:ADV still:ADV already:ADV always:ADV never:ADV often:ADV sometimes:ADV \
usually:ADV again:ADV ever:ADV soon:ADV quite:ADV rather:ADV almost:ADV really:ADV perhaps:ADV maybe:ADV however:ADV \
therefore:ADV thus:ADV hence:ADV instead:ADV otherwise:ADV indeed:ADV else:ADV moreover:ADV furthermore:ADV nevertheless:ADV \
meanwhile:ADV anyway:ADV somewhat:ADV seldom:ADV rarely:ADV hardly:ADV nearly:ADV merely:ADV simply:ADV probably:ADV \
certainly:ADV actually:ADV finally:ADV especially:ADV particularly:ADV generally:ADV recently:ADV currently:ADV \
together:ADV away:ADV back:ADV forward:ADV ahead:ADV apart:ADV aside:ADV abroad:ADV anywhere:ADV everywhere:ADV \
somewhere:ADV nowhere:ADV later:ADV earlier:ADV today:ADV tomorrow:ADV yesterday:ADV tonight:ADV \
yes:INTJ oh:INTJ ah:INTJ hey:INTJ hello:INTJ hi:INTJ okay:INTJ ok:INTJ please:INTJ thanks:INTJ wow:INTJ alas:INTJ \
one:NUM two:NUM three:NUM four:NUM five:NUM six:NUM seven:NUM eight:NUM nine:NUM ten:NUM eleven:NUM twelve:NUM \
thirteen:NUM fourteen:NUM fifteen:NUM sixteen:NUM seventeen:NUM eighteen:NUM nineteen:NUM twenty:NUM thirty:NUM \
forty:NUM fifty:NUM sixty:NUM seventy:NUM eighty:NUM ninety:NUM hundred:NUM thousand:NUM million:NUM billion:NUM \
trillion:NUM zero:NUM dozen:NUM";

/// Yardımcı fiiller: `biçim:lemma:tür:vf[:past]`.
const AUX: &str = "\
be:be:B:base am:be:B:base is:be:B:3sg are:be:B:base was:be:B:past:p were:be:B:past:p been:be:B:pp being:be:B:ing \
have:have:H:base has:have:H:3sg had:have:H:pastpp:p having:have:H:ing \
do:do:D:base does:do:D:3sg did:do:D:past:p done:do:D:pp doing:do:D:ing \
can:can:M:base could:can:M:base may:may:M:base might:may:M:base must:must:M:base shall:shall:M:base \
should:shall:M:base will:will:M:base would:will:M:base ought:ought:M:base \
ca:can:M:base wo:will:M:base sha:shall:M:base ai:be:B:base";

/// Düzensiz fiiller: `base,past,pp` (alternatifler `/` ile).
const IRR_VERBS: &str = "\
arise,arose,arisen awake,awoke,awoken bear,bore,borne/born beat,beat,beaten become,became,become begin,began,begun \
bend,bent,bent bet,bet,bet bid,bid,bid bind,bound,bound bite,bit,bitten bleed,bled,bled blow,blew,blown break,broke,broken \
breed,bred,bred bring,brought,brought broadcast,broadcast,broadcast build,built,built burn,burnt,burnt burst,burst,burst \
buy,bought,bought cast,cast,cast catch,caught,caught choose,chose,chosen cling,clung,clung come,came,come cost,cost,cost \
creep,crept,crept cut,cut,cut deal,dealt,dealt dig,dug,dug draw,drew,drawn dream,dreamt,dreamt drink,drank,drunk \
drive,drove,driven dwell,dwelt,dwelt eat,ate,eaten fall,fell,fallen feed,fed,fed feel,felt,felt fight,fought,fought \
find,found,found flee,fled,fled fling,flung,flung fly,flew,flown forbid,forbade,forbidden forecast,forecast,forecast \
foresee,foresaw,foreseen forget,forgot,forgotten forgive,forgave,forgiven freeze,froze,frozen get,got,got/gotten \
give,gave,given go,went,gone grind,ground,ground grow,grew,grown hang,hung,hung hear,heard,heard hide,hid,hidden \
hit,hit,hit hold,held,held hurt,hurt,hurt input,input,input keep,kept,kept kneel,knelt,knelt know,knew,known \
lay,laid,laid lead,led,led lean,leant,leant leap,leapt,leapt learn,learnt,learnt leave,left,left lend,lent,lent \
let,let,let lie,lay,lain light,lit,lit lose,lost,lost make,made,made mean,meant,meant meet,met,met mislead,misled,misled \
mistake,mistook,mistaken misunderstand,misunderstood,misunderstood offset,offset,offset output,output,output \
overcome,overcame,overcome override,overrode,overridden oversee,oversaw,overseen overtake,overtook,overtaken \
pay,paid,paid prove,proved,proven put,put,put quit,quit,quit read,read,read rebuild,rebuilt,rebuilt redo,redid,redone \
reset,reset,reset rewrite,rewrote,rewritten rid,rid,rid ride,rode,ridden ring,rang,rung rise,rose,risen run,ran,run \
say,said,said see,saw,seen seek,sought,sought sell,sold,sold send,sent,sent set,set,set sew,sewed,sewn shake,shook,shaken \
shed,shed,shed shine,shone,shone shoot,shot,shot show,showed,shown shrink,shrank,shrunk shut,shut,shut sing,sang,sung \
sink,sank,sunk sit,sat,sat sleep,slept,slept slide,slid,slid sling,slung,slung smell,smelt,smelt sow,sowed,sown \
speak,spoke,spoken speed,sped,sped spell,spelt,spelt spend,spent,spent spill,spilt,spilt spin,spun,spun spit,spat,spat \
split,split,split spoil,spoilt,spoilt spread,spread,spread spring,sprang,sprung stand,stood,stood steal,stole,stolen \
stick,stuck,stuck sting,stung,stung stink,stank,stunk stride,strode,stridden strike,struck,struck/stricken \
string,strung,strung strive,strove,striven swear,swore,sworn sweep,swept,swept swell,swelled,swollen swim,swam,swum \
swing,swung,swung take,took,taken teach,taught,taught tear,tore,torn tell,told,told think,thought,thought \
throw,threw,thrown thrust,thrust,thrust tread,trod,trodden undergo,underwent,undergone understand,understood,understood \
undertake,undertook,undertaken undo,undid,undone uphold,upheld,upheld upset,upset,upset wake,woke,woken wear,wore,worn \
weave,wove,woven weep,wept,wept win,won,won wind,wound,wound withdraw,withdrew,withdrawn withhold,withheld,withheld \
withstand,withstood,withstood wring,wrung,wrung write,wrote,written";

/// Düzensiz isimler: `tekil,çoğul`; değişmezler `=` ile (`sheep=`).
const IRR_NOUNS: &str = "\
man,men woman,women child,children person,people foot,feet tooth,teeth goose,geese mouse,mice louse,lice ox,oxen \
die,dice penny,pence criterion,criteria phenomenon,phenomena datum,data medium,media bacterium,bacteria \
curriculum,curricula memorandum,memoranda stratum,strata analysis,analyses basis,bases crisis,crises thesis,theses \
hypothesis,hypotheses diagnosis,diagnoses axis,axes parenthesis,parentheses ellipsis,ellipses synopsis,synopses \
index,indices matrix,matrices vertex,vertices appendix,appendices cactus,cacti fungus,fungi nucleus,nuclei radius,radii \
stimulus,stimuli syllabus,syllabi alumnus,alumni focus,foci locus,loci formula,formulae antenna,antennae \
vertebra,vertebrae larva,larvae schema,schemata knife,knives wife,wives life,lives leaf,leaves half,halves wolf,wolves \
shelf,shelves thief,thieves calf,calves loaf,loaves self,selves elf,elves scarf,scarves dwarf,dwarves hoof,hooves \
policeman,policemen businessman,businessmen fireman,firemen chairman,chairmen grandchild,grandchildren \
sheep= fish= deer= series= species= aircraft= spacecraft= moose= salmon= trout= swine= bison= offspring= means= \
headquarters= corps= chassis= news= physics= mathematics= economics= politics= statistics= lens= crossroads= barracks=";

/// Düzensiz derece: `biçim:lemma:derece:etiket` (derece `c`mp / `s`up / `C` çok sözcüklü cmp / `S` …).
const IRR_DEGREE: &str = "\
better:good:c:ADV_ADJ best:good:s:ADV_ADJ worse:bad:c:ADV_ADJ worst:bad:s:ADV_ADJ \
farther:far:c:ADV_ADJ farthest:far:s:ADV_ADJ further:far:c:ADV_ADJ furthest:far:s:ADV_ADJ \
elder:old:c:ADJ_NOUN eldest:old:s:ADJ \
more:much:C:DET_PRON most:much:S:DET_PRON less:little:L:DET_PRON least:little:M:DET_PRON";

const MONTHS: &str = "january february march april may june july august september october november december \
monday tuesday wednesday thursday friday saturday sunday";

const VERBS: &str = "\
accept access achieve acquire act adapt add adjust admit adopt advise afford agree aim allocate allow alter analyze \
announce answer appear apply appreciate approach approve argue arrange arrive ask assess assign assist assume attach \
attack attempt attend attract avoid bake believe belong benefit block boil borrow bother bounce breathe brush bury \
calculate call care carry cause celebrate change charge chase check cheer chew claim clean clear climb close collect \
combine comment commit communicate compare compete compile complain complete compose compute concern conclude conduct \
configure confirm connect consider consist construct consume contain continue contribute control convert convince \
cook copy correct count cover crash create cross cry cure damage dance debug decide declare decline decrease define \
delay delete deliver demand demonstrate deny depend deploy describe deserve design desire destroy detect determine \
develop die differ disable disagree disappear discover discuss dislike display distribute divide download drag drop \
earn edit educate eliminate embed emerge emphasize employ enable encourage end enforce engage enhance enjoy ensure enter \
establish estimate evaluate examine exceed exchange excite execute exist expand expect experience explain explore \
export express extend extract fail fetch figure file fill filter finish fit fix flow fold follow force form format \
gather generate grab greet guarantee guess handle happen hate head help hesitate hire hope hunt hurry identify ignore \
illustrate imagine implement imply import improve include increase indicate influence inform initialize insert insist \
install integrate intend introduce invent invest investigate invite invoke involve iterate join judge jump kick kill \
kiss knock label land last laugh launch lift like limit link list listen live load locate lock look love maintain \
manage mark marry match matter measure mention merge migrate mind miss mix modify monitor move multiply name need \
note notice obtain occur offer open operate order organize own pack paint parse pass perform permit persuade pick \
place plan play point possess post pour practice prefer prepare present preserve press pretend prevent print proceed \
process produce program promise propose protect provide publish pull punish purchase push qualify query question \
race rain raise reach react realize receive recognize recommend record recover reduce refer reflect refuse regard \
register reject relate relax release rely remain remember remind remove render rent repair repeat replace reply \
report represent request require rescue resolve respond rest restore restrict result retain retire retrieve return \
reveal review rush satisfy save scan schedule score search secure select serve settle share shift shop sign signal \
smile solve sort sound specify spell start stay step stop store study submit succeed suffer suggest supply support \
suppose surprise survive suspect switch talk taste test thank touch trace track trade train transfer transform \
translate travel treat trust try turn type unite update upgrade upload urge use validate value visit vote wait walk \
want warn wash waste watch wish wonder work worry wrap yield";

const NOUNS: &str = "\
ability account action activity address advantage advice age agency agent air amount analysis animal answer apple \
application area argument army art article artist attention audience author authority baby background bag balance \
ball bank bar base basis bed beginning behavior benefit bird birth bit body book border boss bottle bottom box boy \
brain branch bread breakfast brother budget buffer bug building business button buyer cake camera campaign capital \
car card career case cat category cell center century chain chair chance chapter character chart chicken chief child \
choice church city class client climate clock club coffee collection college color column committee community company \
compiler computer concept condition conference connection constant content context contract conversation cost \
country county couple course court cousin crate culture cup customer cycle dad data database daughter day death \
debt decade decision definition degree department description detail device diet difference dinner direction \
director disease distance doctor document dog door dream driver earth economy edge editor education effect effort \
election element emotion employee energy engine engineer environment error event evidence example exception \
exercise experience expert eye face fact factor failure family farm father fault feature feedback field figure film \
finger fire firm fish floor flower food foot force forest form framework freedom friend front fruit function fund \
future game garden gas generation girl goal government grade grandfather group growth guest guide gun hair hand \
hardware head health heart heat height history hole home hospital hotel hour house husband idea image impact \
industry information input instance instruction insurance interest internet interview investment island issue item \
job journey judge key kid kind king kitchen knowledge lab lady lake land language law lawyer layer leader length \
lesson letter level library life light line link list literature location loop loss lot love machine magazine \
management manager map market marriage material math matter meal meaning measure meat media medicine meeting member \
memory message metal method middle mind minute mistake model moment money month morning mother mountain mouth movie \
music nation nature network news newspaper night node noise number object office officer oil opinion opportunity \
option order organization output owner page pain painting paper parameter parent part party password path patient \
pattern payment peace pen people percent period permission person phone photo piece place plane planet plant \
platform player poem poet point police policy pool population position possibility potato power practice president \
pressure price priority problem procedure product profession professor profile program project property protocol \
purpose quality quantity queen question radio range rate reader reality reason recipe region relationship \
reputation research resource response result revenue risk river road role room rule safety salad sample scene \
school science screen script sea season secret section sector security server service session setting shape \
shoe side signal sister site situation size skill sky society software soil solution son song sound source space \
speaker speech sport staff stage standard star state statement station step story strategy street string \
structure student studio style subject success sugar summer sun supermarket surface system table task tax tea \
teacher team technology television temperature term test text theory thing thought thread time title tool topic \
town tradition traffic training tree trouble truth type uncle union unit university user valley value variable \
variety vector version video view village voice volume war water way weakness wealth weather website week weight \
wife window wine winter woman wood word worker world writer year youth";

const ADJECTIVES: &str = "\
able absolute academic acceptable accurate active actual additional adequate administrative afraid aggressive alive \
alone amazing ancient angry annual anxious apparent appropriate asleep attractive automatic available average aware \
awful bad basic beautiful big bitter black blind blue bold boring brave brief bright brilliant broad brown busy calm \
capable careful central certain cheap chemical chief civil classic clean clear clever close cold comfortable \
commercial common complete complex comprehensive concrete confident conscious conservative considerable constant \
content convenient cool correct crazy creative critical crucial cultural curious current cute daily dangerous dark \
dead dear decent deep definite delicious dense dependent desperate different difficult digital direct dirty distinct \
domestic double dramatic dry due dull dynamic eager early easy economic educational effective efficient elderly \
electric electronic emotional empty entire environmental equal essential eternal even evil exact excellent exciting \
existing expensive explicit external extra extreme fair false familiar famous fancy far fast fat favorite federal \
fierce final financial fine firm fit flat flexible foreign formal former fortunate free frequent fresh friendly full \
fun functional funny general generic gentle genuine glad global gold good grand grateful great green gross guilty \
happy hard harsh healthy heavy helpful hidden high historical holy honest hot huge human hungry ideal identical \
illegal immediate important impossible impressive independent individual industrial inevitable initial inner \
innocent intelligent intense interesting internal international invalid jealous joint junior key kind large late \
lazy left legal light likely little live local logical lonely long loose loud lovely low loyal lucky mad main major \
male manual married massive mature maximum mean medical mental mere middle mild military minimum minor mobile modern \
moral mutual narrow national native natural nearby neat necessary negative nervous neutral new nice noble normal \
notable numerous obvious odd official old open opposite optional ordinary organic original other outer overall \
painful pale parallel particular passive past patient perfect permanent personal physical plain pleasant polite \
political poor popular positive possible potential powerful practical precious precise present pretty previous \
primary prime prior private probable professional profound proper proud public pure quick quiet rapid rare raw \
ready real reasonable recent red regular relative relevant reliable religious remote responsible rich right rigid \
rough round royal rude rural sad safe same scared secure senior sensitive separate serious severe sexual shallow \
sharp short shy sick significant silent silly similar simple single slight slow small smart smooth social soft \
solid sorry sound southern spare special specific stable static steady steep sticky stiff strange strict strong \
stupid subtle sudden sufficient suitable super sure sweet tall technical temporary terrible thick thin tight tiny \
tired top total tough traditional true typical ugly ultimate unable unique universal unknown unusual upper urban \
useful usual valid valuable various vast virtual visible vital warm weak wealthy weird wet white whole wide wild \
willing wise wonderful wooden working worth wrong yellow young";

const ADVERBS: &str = "\
abruptly absolutely accordingly accurately additionally alike altogether apparently approximately automatically \
badly barely basically briefly carefully clearly closely commonly completely constantly correctly deeply definitely \
directly easily effectively entirely equally essentially eventually exactly explicitly extremely fairly fast \
frequently fully gently gradually greatly happily heavily highly honestly immediately increasingly initially \
largely lately likewise literally loudly mainly mostly naturally necessarily newly normally obviously occasionally \
officially originally partly perfectly personally possibly precisely previously primarily promptly properly quickly \
quietly randomly readily regularly relatively respectively roughly sadly safely seemingly separately seriously \
sharply significantly silently similarly slightly slowly smoothly solely specifically steadily strictly strongly \
subsequently successfully suddenly sufficiently supposedly surely surprisingly temporarily thoroughly totally \
truly typically ultimately unfortunately uniquely virtually well widely";

/// İsim/fiil homografları (her ikisi de üretken okumadır).
const NOUN_VERB: &str = "\
access act address aim alarm alert answer appeal approach attack attempt award back balance ban bank bark bear beat \
benefit bet bid bill bite blame block blow board boat bomb book boost bother bottle bounce bow box brake break \
breath bridge brush bubble budget bug build burn bury butter buzz cable call camp cancel cap care cash cast catch \
cause chain chair challenge chance change charge chart chase cheat check cheer chip claim class clean click climb \
clip clock close cloud club coach code coin comment compound concern conduct conflict construct contact content \
contest contract contrast control cook copy cost count cover crack crash credit crop cross crowd crush cry cup cure \
curve cut cycle damage dance date deal debate debut decline decrease delay demand deposit design desire detail \
display dive divorce dock document doubt draft drain draw dream dress drill drink drive drop drum dump dust earn \
echo edge edit effect email end engineer escape estimate exchange excuse exercise exhibit exit experience export \
eye face fail fall fan farm fax fear feature feed fence fight figure file fill film finance finish fire fish fix \
flag flash fleet flight float flood floor flow flower fly focus fold force forecast form frame freeze fuel function \
fund garden gather gift glance glue goal grade graph grip ground group grow guarantee guard guess guide hammer hand \
handle harm head heat help hide highlight hint hit hold hook hope host hunt hurt ice impact import impress increase \
index influence input insult interest interview iron issue jam joke judge jump keep key kick kill kiss knock label \
land last laugh launch lead leak lean leap level license lie lift light like limit line link list load loan lock \
look loop love mail man manage map march mark market mask match matter mean measure meet melt merge message mind \
mine minute mirror miss mix mode model monitor move murder nail name need nest note notice number object offer \
order outline output pack package page paint pair park part party pass paste patch pause pay peak permit phone \
pick picture pilot pin pitch place plan plant plate play plot plug point poison pole poll pool post pour practice \
present press price print process produce profile program progress project promise protest prove pull pump punch \
purchase push puzzle query question queue quote race rain raise range rank rate reach read record reduce refund \
refuse regard reject release rent repair repeat reply report request rescue research reserve reset respect rest \
result return review reward ride ring rise risk rock roll root round rule run rush sail sample save scale scan \
scare schedule score scratch screen script search season seat second secure sense sentence separate serve service \
set settle shade shake shape share shell shelter shift ship shock shoot shop shot show shower shut sign signal \
sink sketch ski skin slide slip smell smile smoke snap snow sort sound source space spell spike spin split sponsor \
spot spray spread spring square squeeze stack staff stage stamp stand star start state station stay steal step \
stick sting stock stop store storm stress stretch strike string strip structure study stuff style subject \
suit supply support surface surprise survey suspect swap swing switch table tag talk tap target task taste tax \
team tear telephone tempt test text thread threat tie time tip title toast top total touch tour trace track trade \
train transfer transport trap travel treat trend trial trick trip trouble trust try turn twist type upgrade use \
value view visit voice vote wait walk wander want warn wash waste watch water wave wear weight whip whisper wind \
wish witness wonder word work worry wrap yield zone flies fly record";

/// Biçimsel çekim çözümlemesinden muaf yüzeyler (görünüşte ekli ama ekli olmayan sözcükler).
const NO_INFLECT: &str = "\
news lens always perhaps whereas series species means physics mathematics economics politics statistics thus yes \
this his its hers ours yours theirs us was has is whereby bias alias atlas \
canvas chaos gas bus plus minus status focus campus census virus radius versus corpus bonus genius \
ring thing king sing wing bring string spring sting swing cling fling sling evening morning ceiling during \
nothing something anything everything pudding sibling darling herring shilling wedding lightning awning \
bed red need speed seed feed hundred indeed sacred naked wicked rugged ragged crooked wretched beloved kindred \
shred sled breed bleed greed creed steed embed";

// ---------------------------------------------------------------------------
// Ayrıştırılmış sözlük
// ---------------------------------------------------------------------------

/// Ayrıştırılmış sözlük (süreç başına bir kez).
pub struct Lexicon {
    pub closed: FxHashMap<&'static str, Closed>,
    pub aux: FxHashMap<&'static str, Aux>,
    pub irr_verb: FxHashMap<&'static str, Vec<IrrVerb>>,
    pub irr_noun: FxHashMap<&'static str, IrrNoun>,
    pub irr_degree: FxHashMap<&'static str, IrrDegree>,
    pub months: FxHashSet<&'static str>,
    /// Lemma → açık sınıf bitleri (`cls::*`).
    pub open: FxHashMap<&'static str, u8>,
    /// Çekim çözümlemesine kapalı yüzeyler.
    pub no_inflect: FxHashSet<&'static str>,
    /// Bütün el yapımı lemmalar (kök sözlüğü tohumu), sıralı ve tekil.
    pub lemmas: Vec<&'static str>,
    pub hash: String,
}

fn tag(s: &str) -> u8 {
    match s {
        "NOUN" => pos::NOUN,
        "PROPN" => pos::PROPN,
        "VERB" => pos::VERB,
        "AUX" => pos::AUX,
        "ADJ" => pos::ADJ,
        "ADV" => pos::ADV,
        "PRON" => pos::PRON,
        "DET" => pos::DET,
        "ADP" => pos::ADP,
        "CCONJ" => pos::CCONJ,
        "SCONJ" => pos::SCONJ,
        "PART" => pos::PART,
        "NUM" => pos::NUM,
        "INTJ" => pos::INTJ,
        "NOUN_VERB" => pos::NOUN_VERB,
        "ADJ_NOUN" => pos::ADJ_NOUN,
        "ADV_ADJ" => pos::ADV_ADJ,
        "ADP_SCONJ" => pos::ADP_SCONJ,
        "DET_PRON" => pos::DET_PRON,
        "ADP_ADV" => pos::ADP_ADV,
        "DET_PRON_SCONJ" => pos::DET_PRON_SCONJ,
        "PART_ADP" => pos::PART_ADP,
        "ADV_SCONJ" => pos::ADV_SCONJ,
        "PRON_ADV" => pos::PRON_ADV,
        "VERB_ADP" => pos::VERB_ADP,
        other => panic!("bilinmeyen sözlük etiketi {other}"),
    }
}

/// Zamir kodu → (bit alanı, belirsiz mi).
fn pron_code(c: &str) -> (u8, bool) {
    let b = c.as_bytes();
    assert_eq!(b.len(), 3, "zamir kodu {c}");
    let mut v = match b[0] {
        b'1' => 1,
        b'2' => 2,
        b'3' => 3,
        _ => 0,
    };
    let mut amb = false;
    match b[1] {
        b's' => v |= pron::SG,
        b'p' => v |= pron::PL,
        b'x' => {
            v |= pron::SG | pron::PL;
            amb = true
        }
        _ => {}
    }
    let form = match b[2] {
        b'n' => pron::NOM,
        b'a' => pron::ACC,
        b'd' => pron::POSS_DET,
        b'p' => pron::POSS_PRON,
        b'r' => pron::REFL,
        b'D' => pron::DEM,
        b'w' => pron::WH,
        b'b' => {
            amb = true;
            pron::NOM
        }
        b'q' => {
            amb = true;
            pron::POSS_DET
        }
        b'h' => {
            amb = true;
            pron::ACC
        }
        b'T' => return (pron::ARTICLE | 1, false),
        b'I' => return (pron::ARTICLE | 2 | pron::SG, false),
        _ => 0,
    };
    (v | (form << 4), amb)
}

fn vf_code(s: &str) -> u8 {
    match s {
        "base" => vf::BASE,
        "3sg" => vf::PRES3SG,
        "past" => vf::PAST,
        "pp" => vf::PASTPART,
        "ing" => vf::PRESPART,
        "pastpp" => vf::PAST_PP,
        other => panic!("bilinmeyen biçim {other}"),
    }
}

impl Lexicon {
    fn parse() -> Lexicon {
        let mut closed = FxHashMap::default();
        for e in CLOSED.split_whitespace() {
            let mut it = e.split(':');
            let w = it.next().unwrap();
            let p = tag(it.next().unwrap());
            let (pr, amb) = it.next().map(pron_code).unwrap_or((0, false));
            closed.insert(w, Closed { pos: p, pron: pr, pron_amb: amb });
        }
        let mut aux = FxHashMap::default();
        for e in AUX.split_whitespace() {
            let f: Vec<&'static str> = e.split(':').collect();
            let kind = match f[2] {
                "B" => AuxKind::Be,
                "H" => AuxKind::Have,
                "D" => AuxKind::Do,
                _ => AuxKind::Modal,
            };
            aux.insert(f[0], Aux { lemma: f[1], kind, vf: vf_code(f[3]), past: f.get(4) == Some(&"p") });
        }
        let mut irr_verb: FxHashMap<&'static str, Vec<IrrVerb>> = FxHashMap::default();
        let mut open: FxHashMap<&'static str, u8> = FxHashMap::default();
        for e in IRR_VERBS.split_whitespace() {
            let f: Vec<&'static str> = e.split(',').collect();
            let base = f[0];
            *open.entry(base).or_insert(0) |= cls::V;
            let mut add = |form: &'static str, v: u8| {
                let list = irr_verb.entry(form).or_default();
                if let Some(x) = list.iter_mut().find(|x| x.lemma == base) {
                    x.vf = merge_vf(x.vf, v);
                } else {
                    list.push(IrrVerb { lemma: base, vf: v });
                }
            };
            for p in f[1].split('/') {
                if p != base {
                    add(p, vf::PAST);
                }
            }
            for p in f[2].split('/') {
                if p != base {
                    add(p, vf::PASTPART);
                }
            }
            if f[1].split('/').any(|p| p == base) || f[2].split('/').any(|p| p == base) {
                // base = past/pp (put, cut, come): taban biçimi belirsiz
                let both = f[1].split('/').any(|p| p == base) && f[2].split('/').any(|p| p == base);
                add(
                    base,
                    if both {
                        vf::BASE_PAST_PP
                    } else if f[2].split('/').any(|p| p == base) {
                        vf::BASE_PP
                    } else {
                        vf::BASE_PAST
                    },
                );
            }
        }
        let mut irr_noun = FxHashMap::default();
        for e in IRR_NOUNS.split_whitespace() {
            if let Some(w) = e.strip_suffix('=') {
                irr_noun.insert(w, IrrNoun { lemma: w, plural: false, invariant: true });
                *open.entry(w).or_insert(0) |= cls::N;
                continue;
            }
            let (sg, pl) = e.split_once(',').unwrap();
            irr_noun.insert(pl, IrrNoun { lemma: sg, plural: true, invariant: false });
            *open.entry(sg).or_insert(0) |= cls::N;
        }
        let mut irr_degree = FxHashMap::default();
        for e in IRR_DEGREE.split_whitespace() {
            let f: Vec<&'static str> = e.split(':').collect();
            let d = match f[2] {
                "c" => crate::registry::degree::CMP,
                "s" => crate::registry::degree::SUP,
                "C" => crate::registry::degree::CMP_PERIPH,
                "S" => crate::registry::degree::SUP_PERIPH,
                "L" => crate::registry::degree::CMP_LESS,
                _ => crate::registry::degree::SUP_LEAST,
            };
            irr_degree.insert(f[0], IrrDegree { lemma: f[1], degree: d, pos: tag(f[3]) });
        }
        let months: FxHashSet<&'static str> = MONTHS.split_whitespace().collect();
        for (list, c) in [(VERBS, cls::V), (NOUNS, cls::N), (ADJECTIVES, cls::A), (ADVERBS, cls::R), (NOUN_VERB, cls::N | cls::V)] {
            for w in list.split_whitespace() {
                *open.entry(w).or_insert(0) |= c;
            }
        }
        for w in ["good", "bad", "far", "old", "little"] {
            *open.entry(w).or_insert(0) |= cls::A;
        }
        let no_inflect: FxHashSet<&'static str> = NO_INFLECT.split_whitespace().collect();
        let mut lemmas: Vec<&'static str> = open.keys().copied().collect();
        lemmas.extend(aux.values().map(|a| a.lemma));
        lemmas.extend(closed.keys().copied());
        lemmas.extend(months.iter().copied());
        lemmas.sort_unstable();
        lemmas.dedup();
        let mut d = Digest::new();
        d.str(LEXICON_VERSION);
        for t in [CLOSED, AUX, IRR_VERBS, IRR_NOUNS, IRR_DEGREE, MONTHS, VERBS, NOUNS, ADJECTIVES, ADVERBS, NOUN_VERB, NO_INFLECT] {
            d.str(t);
        }
        Lexicon { closed, aux, irr_verb, irr_noun, irr_degree, months, open, no_inflect, lemmas, hash: d.finish_hex() }
    }

    /// Lemmanın açık sınıf bitleri.
    #[inline]
    pub fn class_of(&self, lemma: &str) -> u8 {
        self.open.get(lemma).copied().unwrap_or(0)
    }

    /// Kapalı sınıf ya da yardımcı fiil mi?
    pub fn is_function_word(&self, w: &str) -> bool {
        self.closed.contains_key(w) || self.aux.contains_key(w)
    }
}

/// İki biçim adayını birleştirir (`past` + `pp` → `past|pp`).
pub fn merge_vf(a: u8, b: u8) -> u8 {
    use vf::*;
    if a == b {
        return a;
    }
    let bits = |v: u8| -> u8 {
        match v {
            BASE => 1,
            PAST => 2,
            PASTPART => 4,
            PAST_PP => 6,
            BASE_PAST_PP => 7,
            BASE_PP => 5,
            BASE_PAST => 3,
            _ => 0,
        }
    };
    match bits(a) | bits(b) {
        6 => PAST_PP,
        7 => BASE_PAST_PP,
        5 => BASE_PP,
        3 => BASE_PAST,
        _ => a,
    }
}

static LEX: OnceLock<Lexicon> = OnceLock::new();

/// Süreç geneli sözlük.
pub fn lexicon() -> &'static Lexicon {
    LEX.get_or_init(Lexicon::parse)
}

/// Sözlük tablolarının özeti (plan özetine girer).
pub fn lexicon_hash() -> &'static str {
    &lexicon().hash
}

/// Düzensiz fiilin tablo biçimleri: taban → `(geçmiş, geçmiş ortaç)` (ilk seçenek). Faz 2 paradigma
/// tamamlama içindir; Faz 1 çözümlemesini ve [`lexicon_hash`] özetini etkilemez (aynı tablo).
pub fn irregular_forms(base: &str) -> Option<(&'static str, &'static str)> {
    static M: OnceLock<FxHashMap<&'static str, (&'static str, &'static str)>> = OnceLock::new();
    M.get_or_init(|| {
        let mut m = FxHashMap::default();
        for e in IRR_VERBS.split_whitespace() {
            let f: Vec<&'static str> = e.split(',').collect();
            if f.len() == 3 {
                let first = |s: &'static str| s.split('/').next().unwrap_or(s);
                m.entry(f[0]).or_insert((first(f[1]), first(f[2])));
            }
        }
        m
    })
    .get(base)
    .copied()
}

/// Aux tablosundaki yardımcı fiil mi (`be/have/do` ya da kip)?
pub fn aux_kind(w: &str) -> Option<AuxKind> {
    lexicon().aux.get(w).map(|a| a.kind)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_parse_and_cover_paradigms() {
        let l = lexicon();
        assert_eq!(l.irr_verb["went"][0].lemma, "go");
        assert_eq!(l.irr_verb["went"][0].vf, vf::PAST);
        assert_eq!(l.irr_verb["written"][0].vf, vf::PASTPART);
        assert_eq!(l.irr_verb["made"][0].vf, vf::PAST_PP);
        assert_eq!(l.irr_verb["put"][0].vf, vf::BASE_PAST_PP);
        assert_eq!(l.irr_verb["come"][0].vf, vf::BASE_PP);
        assert_eq!(l.irr_verb["lay"][0].lemma, "lie", "lay: lie geçmişi");
        assert_eq!(l.class_of("lay") & cls::V, cls::V, "lay: kendi tabanı");
        assert_eq!(l.irr_noun["children"].lemma, "child");
        assert!(l.irr_noun["sheep"].invariant);
        assert_eq!(l.irr_degree["better"].lemma, "good");
        assert_eq!(l.class_of("record"), cls::N | cls::V);
        assert_eq!(l.class_of("fly") & cls::V, cls::V);
        assert_eq!(l.closed["you"].pron & 3, 2);
        assert!(l.closed["you"].pron_amb);
        assert_eq!(l.aux["did"].kind, AuxKind::Do);
        assert!(l.aux["did"].past);
        assert!(l.months.contains("march"));
        assert!(l.irr_verb.len() > 230, "{}", l.irr_verb.len());
        assert!(l.lemmas.len() > 1500, "{}", l.lemmas.len());
        assert_eq!(lexicon_hash().len(), 64);
    }
}
