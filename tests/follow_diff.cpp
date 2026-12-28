// Two fresh sessions per step. One produces row inputs, the other drives the pinned reference.
#include "ds41_grammar_mask.hpp"
#include <cassert>
#include <bit>
#include <iostream>
#include <sstream>
using namespace ds41::grammar;
extern "C" ds41_grammar_hooks_t session(uint32_t);
using V = std::vector<int32_t>;
constexpr int n=128, eos=1;
static ds41_grammar_hooks_t real;
static int calls, last;
static int observe(void* p,const int32_t* tokens,size_t count) {
    assert(count==1); ++calls;
    return last=real.advance_committed(p,tokens,count);
}
static std::string list(const V& v) {
    std::string r="[";
    for(int t:v) r+=(r=="["?" ":", ")+std::to_string(t);
    return r+(v.empty()?"]":" ]");
}
static int cases=0;
void test(unsigned kind,V draft,V wanted,int budget) {
    assert(wanted.size()==draft.size()+1);
    ds41::SampleParams sp{};
    sp.temperature=0;
    std::string prior;
    for(int world: {1,2,4}) {
        GrammarController reference, input;
        auto a=session(kind), b=session(kind);
        real=a; last=0;calls=0;
        a.advance_committed=observe;
        assert(reference.install(&a) && input.install(&b));
        auto logits=[&](const V& seq,std::vector<float>& v) {
            const int t=wanted.at(seq.size()-1);
            v.assign(n,-20.f);
            if(t<0) v.at(-t)=std::numeric_limits<float>::quiet_NaN();
            else v.at(t)=4.f;
        };
        auto answer=run_spec_verify_step_reference(reference,{0},draft,n,sp,budget,eos,world,logits);
        ++cases;
        assert(answer.finished==(answer.finish_reason!=0));
        assert(calls==int(answer.emitted.size())+(last==kAdvanceDeadEnd));
        const char* why=answer.finish_reason==0?"Again":answer.finish_reason==1?"End":
            answer.finish_reason==2?"Limit":last==kAdvanceDeadEnd?"Stuck":"Numbers";
        std::vector<uint32_t> masks(wanted.size()*4);
        std::vector<uint8_t> active(wanted.size());
        assert(input.build_verify_masks(draft.data(),draft.size(),4,masks.data(),active.data()));
        V seq={0}, inputs;
        std::ostringstream bits;
        for(size_t i=0;i<wanted.size();i++){
            if(i) seq.push_back(draft[i-1]);
            std::vector<float> v;
            logits(seq,v);
            auto got=sample_masked_token_exact(v.data(),n,i,sp,active[i]?masks.data()+i*4:nullptr,4,world);
            bits<<" "<<std::bit_cast<uint64_t>(got.score);
            inputs.push_back(got.faulted?-1:got.token_id);
        }
        std::ostringstream out;
        out<<"CASE "<<kind<<" "<<budget<<" "<<list(draft)<<" "<<list(inputs)<<" "<<list(answer.emitted)
           <<" "<<answer.accepted_drafts<<" "<<why<<bits.str();
        if (prior.empty()) prior=out.str();
        assert(prior==out.str());
    }
    std::cerr<<prior<<"\n";
}
// The correction and the ordinary bonus row must both return a live session.
// A new session would need '[' before it could choose true, so it cannot pass.
void carry(bool mismatch,int world) {
    GrammarController grammar;
    auto hooks=session(0);
    assert(grammar.install(&hooks));
    ds41::SampleParams sp{};sp.temperature=0;
    auto logits=[](const V& prefix,std::vector<float>& scores){
        scores.assign(n,-7.f);
        int choices[]={31,64,96};
        scores[choices[prefix.size()-1]]=10.f;
    };
    auto first=run_spec_verify_step_reference(grammar,{0},mismatch?V{95}:V{},n,sp,3,eos,world,logits);
    assert(!first.finished && first.emitted==V{31} && first.accepted_drafts==0);
    auto second=run_spec_verify_step_reference(grammar,{0,31},{64},n,sp,2,eos,world,logits);
    assert(second.finished && second.finish_reason==1 && second.emitted==V({64,96}) && second.accepted_drafts==1);
    std::cerr<<"CARRY "<<world<<" "<<mismatch<<" "<<list(first.emitted)<<" "<<list(second.emitted)<<"\n";
}

// Ask for the actual next mask after the first pass. The rejected trigger is itself legal.
// It must not start the JSON grammar. A smaller budget stops the other case inside the array.
void second_pass(bool trigger,int world) {
    GrammarController grammar;
    auto hooks=session(trigger?2:0);
    assert(grammar.install(&hooks));
    ds41::SampleParams sp{}; sp.temperature=0;
    const int target=trigger?65:31, left=trigger?3:2;
    auto logits=[&](const V& prefix,std::vector<float>& scores){
        scores.assign(n,-7.f);
        scores[prefix.size()==1?target:64]=10.f;
    };
    uint32_t before[4]={}, after[4]={};
    uint8_t active=0;
    assert(grammar.build_verify_masks(nullptr,0,4,before,&active) && active);
    if(trigger)assert((before[100/32]>>(100%32))&1);
    auto first=run_spec_verify_step_reference(grammar,{0},trigger?V{100}:V{},n,sp,left,eos,world,logits);
    assert(!first.finished && first.emitted==V{target} && first.accepted_drafts==0);
    assert(grammar.build_verify_masks(nullptr,0,4,after,&active) && active);
    assert((after[64/32]>>(64%32))&1);
    auto second=run_spec_verify_step_reference(grammar,{0,target},{},n,sp,left-1,eos,world,logits);
    assert(second.finished==!trigger && second.finish_reason==(trigger?0:2));
    assert(second.emitted==V{64} && second.accepted_drafts==0);
    std::cerr<<"SECOND "<<world<<" "<<trigger<<" "<<first.emitted[0]<<" "<<second.emitted[0]<<" "<<int(second.finish_reason);
    for(auto word:after)std::cerr<<" "<<word;
    std::cerr<<"\n";
}

int main(){
    for(int world: {1,2,4}) for(bool trigger:{false,true}) second_pass(trigger,world);
    for(int world: {1,2,4}) for(bool mismatch:{false,true}) carry(mismatch,world);
    {
        GrammarController deferred;
        auto hooks=session(2);
        assert(deferred.install(&hooks));
        int32_t tok=eos;
        assert(deferred.advance_committed(&tok,1)==kAdvanceDeadEnd);
        std::cerr<<"Direct hook rejected EOS before the trigger\n";
    }
    for(int left=1;left<=5;left++){
        test(4,{127,12},{127,12,-65},left);
        test(4,{127,12},{127,-12,1},left);
        test(1,{32,1},{32,1,-65},left);
        test(1,{32,63},{32,63,1},left);
        test(2,{1},{1,-31},left);
        test(2,{100,31,64,96},{100,31,64,96,-65},left);
        test(2,{65,100,31,95},{65,100,31,95,96},left);
        test(5,{100,31},{100,31,-64},left);
        test(3,{31},{31,1},left);
        for(int x:{64,95,65}) for(int y:{64,95,65,-65}) {
            test(0,{31,x,96},{31,y,96,-65},left);
            test(0,{31,x},{31,y,96},left);
            test(0,{x},{31,y},left);
        }
        test(0,{},{31},left);
        test(0,{}, {-64},left);
    }
    assert(cases==235*3);
}
