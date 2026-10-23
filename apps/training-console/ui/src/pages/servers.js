import {request} from '../api/client.js';
const PREFIX='/api/integrations/v1';
const statuses={queued:'排队',running:'运行中',recovering:'恢复核对',canceling:'取消中',succeeded:'已完成',failed:'执行失败',validation_failed:'校验未通过',canceled:'已取消'};
const scheduling={enabled:'启用',draining:'排空',disabled:'停用',retired:'退役'};
const health={online:'在线',offline:'离线',unknown:'未连接'};
const $=id=>document.getElementById(id);
const element=(tag,text,className)=>{const node=document.createElement(tag);if(text!==undefined)node.textContent=text;if(className)node.className=className;return node;};

export class ServersPage {
  constructor() {
    this.filter=null;this.cursor=null;this.timer=null;this.busy=false;this.generation=0;
    $('refresh-servers').onclick=()=>this.refresh();
    $('include-retired').onchange=()=>this.refresh();
    $('clear-server-filter').onclick=()=>{this.filter=null;void this.refresh();};
    $('load-more-jobs').onclick=()=>this.loadJobs(true);
    $('close-job-detail').onclick=()=>{$('job-detail').hidden=true;history.replaceState(null,'','#servers');};
  }
  start() {this.stop();void this.refresh();this.timer=setInterval(()=>this.refresh(),5000);}
  stop() {clearInterval(this.timer);this.timer=null;}
  error(error){$('registry-error').textContent=error.message;$('registry-error').hidden=false;}
  async refresh() {
    if(this.busy)return;this.busy=true;$('registry-error').hidden=true;
    try {
      const {data}=await request(PREFIX+'/servers?include_retired='+$('include-retired').checked);
      $('gateway-name').textContent=data.gateway.display_name;$('gateway-url').textContent=data.gateway.url;
      $('node-total').textContent=data.registered_server_count;$('node-online').textContent=`${data.online_server_count} 台在线`;
      $('node-schedulable').textContent=data.schedulable_server_count;$('job-total').textContent=data.global_counts.total;
      $('job-queued').textContent=data.unassigned_counts.queued;
      $('server-rows').replaceChildren();$('servers-empty').hidden=data.servers.length>0;
      for(const server of data.servers) {
        const row=element('tr'),name=element('td'),button=element('button',server.display_name,'server-name');
        button.onclick=()=>{this.filter=server.server_id;void this.loadJobs(false);};
        name.append(button,element('small',server.server_id,'node-id'));row.append(name);
        row.append(element('td',`${health[server.worker_status]} / ${scheduling[server.scheduling_status]}`));
        for(const value of [server.counts.total,server.counts.queued,server.counts.running,server.counts.succeeded,`${server.counts.failed} / ${server.counts.validation_failed}`])row.append(element('td',String(value)));
        const actions=element('td'),select=element('select');select.setAttribute('aria-label',`${server.display_name} 调度状态`);
        for(const [value,label] of Object.entries(scheduling)){const option=element('option',label);option.value=value;select.append(option);}
        select.value=server.scheduling_status;
        select.onchange=async()=>{select.disabled=true;try{await request(`${PREFIX}/servers/${server.server_id}/scheduling`,{method:'POST',body:{scheduling_status:select.value}});await this.refresh();}catch(error){this.error(error);select.value=server.scheduling_status;}finally{select.disabled=false;}};
        actions.append(select);row.append(actions);$('server-rows').append(row);
      }
      await this.loadJobs(false);
    }catch(error){this.error(error);}finally{this.busy=false;}
  }
  async loadJobs(append=false) {
    const generation=++this.generation;
    try {
      const query=new URLSearchParams({limit:'20'});if(this.filter)query.set('server_id',this.filter);if(append&&this.cursor)query.set('cursor',this.cursor);
      const {data}=await request(PREFIX+'/training-jobs?'+query);
      if(generation!==this.generation)return;
      if(!append)$('job-rows').replaceChildren();
      for(const job of data.items){const row=element('tr'),action=element('td'),link=element('button',`${job.action_id} / ${job.trajectory_revision}`,'server-name');link.onclick=()=>this.openJob(job.job_id);action.append(link);row.append(action,element('td',job.job_id),element('td',job.training_server_id||'未分配'),element('td',`${statuses[job.status]||job.status} / ${job.stage}`),element('td',new Date(job.created_at).toLocaleString('zh-CN')));$('job-rows').append(row);}
      this.cursor=data.next_cursor;$('load-more-jobs').hidden=!this.cursor;
      $('jobs-empty').hidden=$('job-rows').children.length>0;$('jobs-filter').textContent=this.filter?'节点 '+this.filter:'全部服务器';
    }catch(error){this.error(error);}
  }
  async openJob(jobId) {
    try {
      const {data}=await request(PREFIX+'/training-jobs/'+encodeURIComponent(jobId));
      $('job-detail').hidden=false;$('job-detail-title').textContent=data.action_id+' · '+data.trajectory_revision;
      $('job-detail-state').textContent=`${statuses[data.status]||data.status} / ${data.stage} · JOB ${data.job_id}`;
      $('job-detail-reason').textContent=data.queue_reason;$('job-detail-summary').replaceChildren();
      for(const [label,value] of [['训练服务器',data.training_server_id||'尚未分配'],['机器人',data.summary.robot||'go2'],['并行环境',data.summary.num_envs??'—'],['目标迭代',data.summary.iterations??'—'],['配置摘要',data.config_hash||'—']])$('job-detail-summary').append(element('dt',label),element('dd',String(value)));
      $('job-detail-config').textContent=JSON.stringify(data.resolved_config,null,2);
      history.replaceState(null,'','#training-jobs/'+data.job_id);
    }catch(error){this.error(error);}
  }
}
